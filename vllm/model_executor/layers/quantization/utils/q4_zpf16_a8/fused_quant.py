# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-pass per-token INT8 activation quantization, optionally fused with
the op that produces the activation.

One program holds a whole row in registers, so the row is read once (the
ported ``int8_act_quant`` reads it twice and is latency-bound at decode
batch sizes). The quantization arithmetic is Meta's (``int8_act_quant``):
``scale = fp16(max(amax * fp32(1/127), 2^-24))``, codes rounded half to even
from the exact quotient, clamped to [-127, 127], plus the INT32 code sum of
each group. Fused producers, each rounded to BF16 before quantizing exactly as
the unfused BF16 op would be:

  NORM  Gemma RMSNorm, ``x * rsqrt(mean(x^2) + eps) * (1 + w)`` in FP32
  GATE  ``sigmoid(gate) * x`` with the sigmoid rounded to BF16 first
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .int8_act_quant import _INV_127, _max_nan

# Rows wider than this take the two-pass int8_act_quant.
MAX_ROW = 16384


@triton.jit
def _produce(X, G, W, row, stride_x, stride_g, eps, k, kmask, K: tl.constexpr,
             NORM: tl.constexpr, GATE: tl.constexpr):  # fmt: skip
    x = tl.load(X + row * stride_x + k, kmask, 0).to(tl.float32)
    if GATE:
        g = tl.load(G + row * stride_g + k, kmask, 0).to(tl.float32)
        s = tl.div_rn(1.0, 1.0 + libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
        x = (s * x).to(tl.bfloat16).to(tl.float32)
    if NORM:
        var = tl.sum(x * x, 0) / K
        x = x * libdevice.rsqrt(var + eps)
        w = tl.load(W + k, kmask, 0).to(tl.float32) + 1.0
        x = (x * w).to(tl.bfloat16).to(tl.float32)
    return x


@triton.jit
def _quant_rows_kernel(
    X,
    G,
    W,
    AMAX,
    Q,
    S,
    GS,
    stride_x,
    stride_g,
    eps,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP: tl.constexpr,
    NORM: tl.constexpr,
    GATE: tl.constexpr,
    HAS_AMAX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK)
    kmask = k < K
    x = _produce(X, G, W, row, stride_x, stride_g, eps, k, kmask, K, NORM, GATE)
    if HAS_AMAX:
        amax = tl.load(AMAX + row).to(tl.float32)
    else:
        amax = tl.reduce(tl.abs(x), 0, _max_nan)
    scale16 = _max_nan(libdevice.mul_rn(amax, _INV_127), 2**-24).to(tl.float16)
    tl.store(S + row, scale16)
    scale = scale16.to(tl.float32)
    inv_scale = 1.0 / scale
    q = libdevice.rint(x * inv_scale)
    r = 2.0 * (x - q * scale)
    odd = libdevice.rint(0.5 * q) != 0.5 * q
    q += ((r > scale) | ((r == scale) & odd)).to(tl.float32)
    q -= ((r < -scale) | ((r == -scale) & odd)).to(tl.float32)
    q = tl.where(q == q, q, 0.0)
    q = tl.clamp(q, -127.0, 127.0)
    tl.store(Q + row * K + k, q.to(tl.int8), kmask)
    gsum = tl.sum(tl.reshape(q.to(tl.int32), (BLOCK // GROUP, GROUP)), 1)
    g = tl.arange(0, BLOCK // GROUP)
    tl.store(GS + row * (K // GROUP) + g, gsum, g < K // GROUP)


@triton.jit
def _rows_amax_kernel(X, G, OUT, stride_x, stride_g, K: tl.constexpr,
                      BLOCK: tl.constexpr, GATE: tl.constexpr):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK)
    kmask = k < K
    x = _produce(X, G, X, row, stride_x, stride_g, 0.0, k, kmask, K, False, GATE)
    tl.store(OUT + row, tl.reduce(tl.abs(x), 0, _max_nan))


def _warps(block: int) -> int:
    return min(16, max(4, block // 512))


def _rows(x: torch.Tensor) -> torch.Tensor:
    return x if x.stride(-1) == 1 else x.contiguous()


def quantize_rows(
    x: torch.Tensor,
    group_size: int,
    norm_weight: torch.Tensor | None = None,
    eps: float = 0.0,
    gate: torch.Tensor | None = None,
    amax: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(codes int8 [M, K], scale fp16 [M], group sums int32 [M, K / gs]) of
    BF16 [M, K] ``x``, after Gemma RMSNorm with ``norm_weight`` or after
    ``sigmoid(gate) *`` when given; ``amax`` (fp32 [M]) replaces the row's."""
    m, k = x.shape
    x = _rows(x)
    gate = _rows(gate) if gate is not None else None
    codes = torch.empty((m, k), device=x.device, dtype=torch.int8)
    scale = torch.empty((m,), device=x.device, dtype=torch.float16)
    gsum = torch.empty((m, k // group_size), device=x.device, dtype=torch.int32)
    if m == 0:
        return codes, scale, gsum
    block = max(triton.next_power_of_2(k), group_size)
    _quant_rows_kernel[(m,)](
        x,
        gate if gate is not None else x,
        norm_weight if norm_weight is not None else x,
        amax if amax is not None else scale,
        codes,
        scale,
        gsum,
        x.stride(0),
        gate.stride(0) if gate is not None else 0,
        eps,
        k,
        block,
        group_size,
        norm_weight is not None,
        gate is not None,
        amax is not None,
        num_warps=_warps(block),
    )
    return codes, scale, gsum


def rows_amax(x: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
    """FP32 [M] max |x| (of ``sigmoid(gate) * x`` when given) per row."""
    m, k = x.shape
    x = _rows(x)
    gate = _rows(gate) if gate is not None else None
    out = torch.empty((m,), device=x.device, dtype=torch.float32)
    if m:
        block = triton.next_power_of_2(k)
        _rows_amax_kernel[(m,)](
            x,
            gate if gate is not None else x,
            out,
            x.stride(0),
            gate.stride(0) if gate is not None else 0,
            k,
            block,
            gate is not None,
            num_warps=_warps(block),
        )
    return out
