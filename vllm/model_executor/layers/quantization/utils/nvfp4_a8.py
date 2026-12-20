# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 weights times per-token INT8 activations on INT8 tensor cores (sm80).

An NVFP4 weight is an E2M1 code per element, an FP8 E4M3 scale per block of
16 along K and an FP32 scale per tensor. Twice an E2M1 value is an integer in
[-12, 12], so the codes expand losslessly to INT8 in registers, and

    y[m, n] = a_scale[m] * global[n] / 2 * sum_b bs[n, b] * dot_b(a, 2 * code)

with each 16-element block's dot exact in INT32 (|dot| <= 16 * 127 * 12).
sm80's INT8 MMA has K = 32, so a K step of 32 covers two blocks: each block's
dot is one MMA with the other block's weights zeroed. The block scales stay
FP8 in memory and are decoded in registers. The FP32 epilogue per block and
output (exact I2F via a magic number, one FMA) is the cost this layout adds
over a group-256 INT4 GEMM.

Checkpoint layout (ModelOpt NVFP4): weight uint8 [N, K/2], element 2j in the
low nibble of byte j; weight_scale float8_e4m3fn [N, K/16]; weight_scale_2
float32 per tensor (per output row here, so merged projections keep theirs).
"""

import functools
import json
import os

import torch
import triton
import triton.language as tl

@triton.jit
def _e2m1_x2(nib):
    """E2M1 codes (int32, 0..15) -> twice their value as int32 in [-12, 12]:
    magnitudes 0, 1, 2, 3, 4, 6, 8, 12, i.e. (2 + odd) << (i / 2 - 1) from 2 on."""
    i = nib & 7
    mag = tl.where(i < 2, i, (2 + (i & 1)) << tl.maximum((i >> 1) - 1, 0))
    return tl.where((nib & 8) != 0, -mag, mag)


@triton.jit
def _e4m3_to_f32(bits):
    """FP8 E4M3 (int32 bit patterns, finite) -> FP32, exact."""
    e = (bits >> 3) & 15
    m = bits & 7
    normal = (((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True)
    value = tl.where(e == 0, m.to(tl.float32) * 0.001953125, normal)
    return tl.where((bits & 0x80) != 0, -value, value)


@triton.jit
def _exact_f32(dot):
    return (dot + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0


@triton.jit
def _nvfp4_a8_tile(A, W, WS, m, n, first, last, M, N: tl.constexpr,
                   K: tl.constexpr, BLOCK_M: tl.constexpr,
                   BLOCK_N: tl.constexpr, STAGES: tl.constexpr):  # fmt: skip
    """FP32 [BLOCK_M, BLOCK_N] sum over K steps of 32 in [first, last) of
    bs * dot per 16-block, without the per-token and per-row scales."""
    m_mask = m < M
    n_mask = n < N
    kk = tl.arange(0, 32)
    low = (kk < 16)[None, :]
    byte = tl.arange(0, 16)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for step in tl.range(first, last, num_stages=STAGES):
        a = tl.load(A + m[:, None] * K + (step * 32 + kk)[None, :], m_mask[:, None], 0)
        packed = tl.load(
            W + n[:, None] * (K // 2) + (step * 16 + byte)[None, :], n_mask[:, None], 0
        ).to(tl.int32)
        codes = tl.reshape(
            tl.join(_e2m1_x2(packed & 15), _e2m1_x2(packed >> 4)), (BLOCK_N, 32)
        ).to(tl.int8)
        scales = tl.load(
            WS + n[:, None] * (K // 16) + (step * 2 + tl.arange(0, 2))[None, :],
            n_mask[:, None],
            0,
        ).to(tl.int32)
        s0, s1 = tl.split(_e4m3_to_f32(scales))
        zero = tl.zeros_like(codes)
        d0 = tl.dot(a, tl.trans(tl.where(low, codes, zero)), out_dtype=tl.int32)
        d1 = tl.dot(a, tl.trans(tl.where(low, zero, codes)), out_dtype=tl.int32)
        acc += _exact_f32(d0) * s0[None, :]
        acc += _exact_f32(d1) * s1[None, :]
    return acc


@triton.jit
def _gate_up_rows(tile, BN: tl.constexpr, N: tl.constexpr):
    lane = tl.arange(0, BN)
    column = tile * (BN // 2) + lane % (BN // 2)
    return column, (column + (lane // (BN // 2)) * (N // 2)).to(tl.int64)


@triton.jit
def _silu_mul(gate, up):
    """silu(gate) * up as eager BF16 PyTorch: gate, up and silu(gate) rounded
    to BF16, the product in FP32."""
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    act = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    return act * up


@triton.jit
def _nvfp4_a8_kernel(
    A,
    AS,
    W,
    WS,
    RS,
    out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_os,
    stride_om: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    STAGES: tl.constexpr,
    GATED: tl.constexpr,
):
    """Without split-K, writes BF16 [M, N] (or silu(gate) * up, [M, N/2]);
    with it, FP32 partials of all N rows, fully scaled."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    split = tl.program_id(2)
    if pid_m * BLOCK_M >= M:
        return
    m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    if GATED:
        column, n = _gate_up_rows(pid_n, BLOCK_N, N)
    else:
        n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        column = n
    steps: tl.constexpr = K // 32
    per_split: tl.constexpr = tl.cdiv(steps, SPLIT_K)
    first = split * per_split
    last = tl.minimum(first + per_split, steps)
    acc = _nvfp4_a8_tile(A, W, WS, m, n, first, last, M, N, K, BLOCK_M, BLOCK_N, STAGES)
    row_scale = tl.load(RS + n, n < N, 0) * 0.5
    acc = acc * tl.load(AS + m, m < M, 0).to(tl.float32)[:, None] * row_scale[None, :]
    m_mask = (m < M)[:, None]
    if GATED:
        n_ok = column < N // 2
    else:
        n_ok = n < N
    if SPLIT_K > 1:
        tl.store(
            out + split.to(tl.int64) * stride_os + m[:, None] * stride_om + n[None, :],
            acc,
            m_mask & n_ok[None, :],
        )
    elif GATED:
        gate, up = tl.split(tl.reshape(acc, (BLOCK_M, 2, BLOCK_N // 2)).trans(0, 2, 1))
        output = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        tl.store(
            out + m[:, None] * stride_om + output[None, :],
            _silu_mul(gate, up),
            m_mask & (output < N // 2)[None, :],
        )
    else:
        tl.store(
            out + m[:, None] * stride_om + n[None, :],
            acc.to(tl.bfloat16),
            m_mask & (n < N)[None, :],
        )


@triton.jit
def _reduce_kernel(P, Y, M, N: tl.constexpr, SPLIT: tl.constexpr,
                   GATED: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """Sums FP32 [SPLIT, M, N] partials in split order into BF16 [M, N], or
    silu(gate) * up into [M, N/2]."""
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    width: tl.constexpr = N // 2 if GATED else N
    row, column = index // width, index % width
    mask = index < tl.cast(M, tl.int64) * width
    plane = tl.cast(M, tl.int64) * N
    a = tl.zeros((BLOCK,), tl.float32)
    b = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SPLIT):
        a += tl.load(P + s * plane + row * N + column, mask, 0)
        if GATED:
            b += tl.load(P + s * plane + row * N + column + N // 2, mask, 0)
    if GATED:
        tl.store(Y + index, _silu_mul(a, b), mask)
    else:
        tl.store(Y + index, a.to(tl.bfloat16), mask)


def nvfp4_a8_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    weight: torch.Tensor,
    block_scale: torch.Tensor,
    row_scale: torch.Tensor,
    gated: bool = False,
    config: dict | None = None,
) -> torch.Tensor:
    """BF16 [M, N] (or silu(gate) * up, [M, N/2], for rows [gate; up]) =
    per-token INT8 ``a`` [M, K] with fp16 ``a_scale`` [M] times the NVFP4
    weight (``weight`` uint8 [N, K/2], ``block_scale`` E4M3 as uint8
    [N, K/16], ``row_scale`` fp32 [N]). K is a multiple of 32."""
    m, k = a.shape
    n = weight.shape[0]
    out = torch.empty((m, n // 2 if gated else n), device=a.device, dtype=torch.bfloat16)
    if m == 0:
        return out
    c = config or default_config(m, n, k)
    split = c["split_k"]
    bm, bn = c["BLOCK_M"], c["BLOCK_N"]
    if split > 1:
        partial = torch.empty((split, m, n), device=a.device, dtype=torch.float32)
        target, stride_os, stride_om = partial, partial.stride(0), n
    else:
        target, stride_os, stride_om = out, 0, out.stride(0)
    grid = (triton.cdiv(n, bn), triton.cdiv(m, bm), split)
    _nvfp4_a8_kernel[grid](
        a, a_scale, weight, block_scale, row_scale, target, m, n, k, stride_os,
        stride_om, bm, bn, split, c["stages"], gated, num_warps=c["warps"],
        num_stages=c["stages"],
    )  # fmt: skip
    if split > 1:
        width = n // 2 if gated else n
        _reduce_kernel[(triton.cdiv(m * width, 1024),)](
            partial, out, m, n, split, gated, 1024, num_warps=4
        )
    return out


def default_config(m: int, n: int, k: int) -> dict:
    if m <= 16:
        bm, bn, warps, stages = 16, 64, 4, 3
    elif m <= 64:
        bm, bn, warps, stages = 32 if m <= 32 else 64, 64, 4, 3
    else:
        bm, bn, warps, stages = 64, 128, 4, 3
    ctas = triton.cdiv(n, bn) * triton.cdiv(m, bm)
    split = 1
    while ctas * split < 108 and split < 8 and (k // 32) // (split * 2) >= 4:
        split *= 2
    return {"BLOCK_M": bm, "BLOCK_N": bn, "warps": warps, "stages": stages,
            "split_k": split}  # fmt: skip


def reference(a, a_scale, weight, block_scale, row_scale, gated=False):
    """Float64 exact math of ``nvfp4_a8_gemm`` before its BF16 output."""
    lut = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12], dtype=torch.float64)
    n = weight.shape[0]
    nib = torch.stack((weight & 15, weight >> 4), -1).reshape(n, -1).long()
    w = lut.to(weight.device)[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
    bs = block_scale.view(torch.float8_e4m3fn).double()
    w = (w.reshape(n, -1, 16) * bs[..., None]).reshape(n, -1)
    y = (a.double() @ w.T) * a_scale.double()[:, None] * row_scale.double()[None] * 0.5
    if gated:
        gate, up = y.chunk(2, dim=-1)
        act = torch.nn.functional.silu(gate.bfloat16().float()).bfloat16()
        y = act.double() * up.bfloat16().double()
    return y


@functools.cache
def _table(device_index: int) -> dict:
    path = os.environ.get("NVFP4_A8_CONFIG")
    if not path:
        name = torch.cuda.get_device_name(device_index).replace(" ", "_")
        path = os.path.join(os.path.dirname(__file__), "nvfp4_a8_configs", f"{name}.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        entries = json.load(f).get("entries", {})
    return {k: sorted((int(r[0]), r[1]) for r in v) for k, v in entries.items()}


def lookup(kind: str, m: int, n: int, k: int, device) -> dict:
    """The tuned config of the first table entry with max M >= m, else the
    default."""
    for max_m, config in _table(device.index).get(f"{kind}:{n}:{k}", []):
        if m <= max_m:
            return config
    return default_config(m, n, k)
