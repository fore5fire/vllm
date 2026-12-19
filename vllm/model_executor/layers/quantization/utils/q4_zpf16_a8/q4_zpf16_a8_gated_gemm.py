# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in this directory (LICENSE.executorch).
#
# Ported from ExecuTorch 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574
# backends/cuda/triton/kernels/q4_zpf16_a8_gated_gemm.py: the @triton.jit kernels and tile tables
# are unchanged; ExecuTorch's AOTI op registration and autotune launchers are
# replaced by vLLM's dispatch in q4_zpf16_a8/dispatch.py.
"""q4_zpf16_a8 gate/up linears with a fused SiLU/mul epilogue.

The weight is a fused gate/up projection, rows ``[gate; up]`` (N = 2 * F) in
the linear kernel layout, and the output is ``silu(gate) * up``, [M, F] BF16.
Each program covers BN weight rows: BN / 2 gate rows and the BN / 2 up rows of
the same output columns, so the epilogue runs on the tile. Gate and up are
rounded to BF16 before the epilogue, exactly as the unfused linear's output
would be, and split-K partials are reduced in a fixed order before it, so every
variant matches its unfused linear followed by ``F.silu(gate) * up`` bit for
bit when both run the same split (and, for the GEMV, the same tile).
``swiglu_fp32`` instead keeps SiLU and the product in FP32 and rounds once, to
the BF16 output: ``gate * (1 / (1 + exp(-gate))) * up`` in FP32 of the BF16
gate and up, with a correctly rounded reciprocal of the FP32 denominator
(eager ``gate * torch.sigmoid(gate) * up`` on CUDA, bit for bit).

``triton::q4_zpf16_a8_gate_up_gemv`` is the dp4a decode GEMV,
``Q4_ZPF16_A8_GATE_UP`` the small-M INT8 tensor-core buckets
(``triton::q4_zpf16_a8_gate_up_m{M}``, M = 4, 8, 16, 32) and
``triton::q4_zpf16_a8_gate_up_prefill`` the INT8 tensor-core prefill GEMM.
"""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from .q4_zpf16_a8_gemv import _q4_zpf16_a8_gemv_rows
from .q4_zpf16_a8_prefill_gemm import _prefill_tile_ids, _q4_zpf16_a8_prefill_tile
from .q4_zpf16_a8_small_m_gemm import _q4_zpf16_a8_tile

# Gate/up rows the small-M buckets serve; larger M takes the prefill GEMM.
GATE_UP_BUCKETS = (4, 8, 16, 32)


# The small-M kernel's tile tables, (BLOCK_M, BLOCK_N, num_warps, stages) per
# bucket and (rows, BLOCK_M, BLOCK_N, num_warps, stages) per dynamic row range,
# retuned for gate/up tiles: the tiles within 6% of the best (CUDA graphs, cold
# L2) for a 39936 x 6656 gate/up linear at 4-32 rows.
_TILE_SPACE = {
    **dict.fromkeys((4, 8, 16), ((16, 128, 4, 3), (16, 128, 4, 2))),
    32: ((32, 128, 4, 2), (32, 64, 4, 3)),
}


_DYNAMIC_M_TILES = (
    (16, 16, 128, 4, 3),
    (32, 32, 128, 4, 2),
)


@triton.jit
def _silu_mul(gate, up, DTYPE: tl.constexpr, SWIGLU_FP32: tl.constexpr):
    """silu(gate) * up of gate and up rounded to DTYPE. In the eager op order
    silu(gate) is rounded to DTYPE before the FP32 product; with SWIGLU_FP32
    SiLU is gate times the correctly rounded reciprocal of the FP32
    denominator 1 + exp(-gate), and SiLU and the product stay FP32."""
    gate = gate.to(DTYPE).to(tl.float32)
    up = up.to(DTYPE).to(tl.float32)
    if SWIGLU_FP32:
        activated = gate * tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    else:
        activated = (gate / (1.0 + libdevice.exp(-gate))).to(DTYPE).to(tl.float32)
    return activated * up


@triton.jit
def _gate_up_rows(tile, BN: tl.constexpr, N: tl.constexpr):
    """The output columns of gate/up tile ``tile`` and its BN weight rows:
    the columns' gate rows, then their up rows."""
    lane = tl.arange(0, BN)
    column = tile * (BN // 2) + lane % (BN // 2)
    return column, (column + (lane // (BN // 2)) * (N // 2)).to(tl.int64)


@triton.jit
def _reduce_gate_up(
    P,
    AS,
    Y,
    M,
    stride_ps,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    SCALE: tl.constexpr,
    SWIGLU_FP32: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sums the FP32 [SPLIT, >=M, N] gate/up partials in split order, times
    the per-token scale when SCALE, and applies the epilogue."""
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, column = index // (N // 2), index % (N // 2)
    mask = index < tl.cast(M, tl.int64) * (N // 2)
    gate = tl.zeros((BLOCK,), tl.float32)
    up = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SPLIT):
        partial = P + s * stride_ps + row * N + column
        gate += tl.load(partial, mask, 0)
        up += tl.load(partial + N // 2, mask, 0)
    if SCALE:
        a_scale = tl.load(AS + row, mask, 0).to(tl.float32)
        gate = gate * a_scale
        up = up * a_scale
    tl.store(Y + index, _silu_mul(gate, up, Y.dtype.element_ty, SWIGLU_FP32), mask)


@triton.jit
def _q4_zpf16_a8_gate_up_gemv(
    XQ,
    AS,
    AG,
    Q,
    S,
    O,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    ROWS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SWIGLU_FP32: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    column, n = _gate_up_rows(tl.program_id(0), BN, N)
    row0 = tl.program_id(1).to(tl.int64) * ROWS
    split = tl.program_id(2)
    sums = _q4_zpf16_a8_gemv_rows(
        XQ, AG, Q, S, O, n, row0, split, M, N, K, SPLIT, ROWS, BK, GROUP_SIZE
    )
    output = tl.program_id(0) * (BN // 2) + tl.arange(0, BN // 2)
    for r in tl.static_range(ROWS):
        row = row0 + r
        val = sums[r]
        if SPLIT == 1:
            val = val * tl.load(AS + row, row < M, 0).to(tl.float32)
            gate, up = tl.split(tl.reshape(val, (2, BN // 2)).trans(1, 0))
            if SWIGLU_FP32:
                gate = tl.where(row < M, gate, 1.0)
            tl.store(
                Y + row * (N // 2) + output,
                _silu_mul(gate, up, Y.dtype.element_ty, SWIGLU_FP32),
                (output < N // 2) & (row < M),
            )
        else:
            tl.store(
                Y + split.to(tl.int64) * M * N + row * N + n,
                val,
                (column < N // 2) & (row < M),
            )


@triton.jit
def _q4_zpf16_a8_gate_up_kernel(
    A,
    AS,
    AG,
    B,
    WS,
    WO,
    out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_os: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    MIN_M: tl.constexpr,
    MAX_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr,
    SWIGLU_FP32: tl.constexpr,
):
    """``q4_zpf16_a8_small_m_gemm._q4_zpf16_a8_kernel`` over gate/up tiles:
    the epilogue into the [M, N/2] output without split-K, else
    per-token-scaled FP32 partials of all N weight rows."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    split = tl.program_id(2)
    if M <= MIN_M or M > MAX_M or pid_m * BLOCK_M >= M:
        return
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    column, n = _gate_up_rows(pid_n, BLOCK_N, N)
    blocks: tl.constexpr = K // 256
    blocks_per_split: tl.constexpr = tl.cdiv(blocks, SPLIT_K)
    first_block = split * blocks_per_split
    last_block = tl.minimum(first_block + blocks_per_split, blocks)
    acc = _q4_zpf16_a8_tile(
        A,
        AG,
        B,
        WS,
        WO,
        m,
        n,
        first_block,
        last_block,
        M,
        N,
        K,
        GROUP_SIZE,
        BLOCK_M,
        BLOCK_N,
        PIPELINE_STAGES,
    )
    acc = acc * tl.load(AS + m, m < M, 0).to(tl.float32)[:, None]
    if SPLIT_K > 1:
        tl.store(
            out
            + split.to(tl.int64) * stride_os
            + m[:, None] * stride_om
            + n[None, :] * stride_on,
            acc,
            (m[:, None] < M) & (column[None, :] < N // 2),
        )
    else:
        gate, up = tl.split(tl.reshape(acc, (BLOCK_M, 2, BLOCK_N // 2)).trans(0, 2, 1))
        if SWIGLU_FP32:
            # Rows past M are never stored; a constant gate lets their FP32
            # epilogue fold away.
            gate = tl.where((m < M)[:, None], gate, 1.0)
        output = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        tl.store(
            out + m[:, None] * stride_om + output[None, :] * stride_on,
            _silu_mul(gate, up, out.dtype.element_ty, SWIGLU_FP32),
            (m[:, None] < M) & (output[None, :] < N // 2),
        )


@triton.jit
def _q4_zpf16_a8_gate_up_prefill_kernel(
    A,
    AS,
    AG,
    B,
    WS,
    WO,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr,
    SWIGLU_FP32: tl.constexpr,
):
    m, tile = _prefill_tile_ids(M, tl.cdiv(N // 2, BLOCK_N // 2), BLOCK_M)
    column, n = _gate_up_rows(tile, BLOCK_N, N)
    acc = _q4_zpf16_a8_prefill_tile(
        A,
        AS,
        AG,
        B,
        WS,
        WO,
        m,
        n,
        M,
        N,
        K,
        GROUP_SIZE,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        PIPELINE_STAGES,
    )
    gate, up = tl.split(tl.reshape(acc, (BLOCK_M, 2, BLOCK_N // 2)).trans(0, 2, 1))
    output = tile * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
    tl.store(
        Y + m[:, None] * (N // 2) + output[None, :],
        _silu_mul(gate, up, Y.dtype.element_ty, SWIGLU_FP32),
        (m < M)[:, None] & (output < N // 2)[None, :],
    )
