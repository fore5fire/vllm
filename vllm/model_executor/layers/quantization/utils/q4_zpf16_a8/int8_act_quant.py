# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in this directory (LICENSE.executorch).
#
# Ported from ExecuTorch 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574
# backends/cuda/triton/kernels/int8_act_quant.py: the @triton.jit kernels and tile tables
# are unchanged except for the AMAX/HAS_AMAX arguments, which take a row amax
# computed elsewhere (the full row of a tensor-parallel shard); ExecuTorch's AOTI
# op registration and launcher are replaced by vLLM's dispatch in
# q4_zpf16_a8/dispatch.py.
"""Per-token symmetric INT8 quantization of BF16 activations.

Each row gets ``scale = fp16(max(amax * fp32(1/127), 2**-24))`` (one FP32
multiply by the FP32 constant nearest 1/127, rounded to FP16 before it is
used; for a BF16 row it equals ``fp16(max(amax / 127, 2**-24))``) and
``codes = clamp(RTNE(x / scale), -127, 127)`` with a true division.
The op also returns the int32 sum of the codes of every ``group_size`` block
(32, 64, 128 or 256 columns), the activation term of a GEMM over weights with
a per-group offset.

The codes round the exact quotient, which is ``torch.round(x.float() / scale)``
bit for bit: an FP32 quotient that is not a half is more than half an ulp away
from one, so its rounding never creates a tie.

Non-finite rows follow ``torch.amax``: a NaN anywhere in a row makes its scale
NaN, and an inf (or an amax beyond the FP16 range times 127) makes it inf. NaN
quotients quantize to 0, so such rows have all-zero codes and dequantize to NaN.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_GROUP_SIZES = (32, 64, 128, 256)


_INV_127 = tl.constexpr(torch.tensor(1 / 127, dtype=torch.float32).item())


@triton.jit
def _max_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _int8_act_quant_kernel(
    X,
    Q,
    S,
    GS,
    AMAX,
    stride_x,
    cols,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    BK: tl.constexpr,
    HAS_AMAX: tl.constexpr,
):
    # Program (row, part) reads the whole row for its amax and quantizes
    # columns [part * cols, (part + 1) * cols).
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    x_row = X + row * stride_x
    if HAS_AMAX:
        amax = tl.load(AMAX + row).to(tl.float32)
    else:
        amax = tl.zeros((), tl.float32)
        for k0 in tl.static_range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            x = tl.load(x_row + k, k < K, 0).to(tl.float32)
            amax = _max_nan(amax, tl.reduce(tl.abs(x), 0, _max_nan))
    scale16 = _max_nan(libdevice.mul_rn(amax, _INV_127), 2**-24).to(tl.float16)
    if part == 0:
        tl.store(S + row, scale16)
    scale = scale16.to(tl.float32)
    inv_scale = 1.0 / scale
    for k0 in range(0, cols, BK):
        k = part * cols + k0 + tl.arange(0, BK)
        x = tl.load(x_row + k, k < K, 0).to(tl.float32)
        # (q +- 1/2) * scale is exact in FP32, so ties and off-by-one roundings
        # of the reciprocal multiply show up exactly in the residual.
        q = libdevice.rint(x * inv_scale)
        r = 2.0 * (x - q * scale)
        odd = libdevice.rint(0.5 * q) != 0.5 * q
        q += ((r > scale) | ((r == scale) & odd)).to(tl.float32)
        q -= ((r < -scale) | ((r == -scale) & odd)).to(tl.float32)
        q = tl.where(q == q, q, 0.0)
        q = tl.clamp(q, -127.0, 127.0)
        tl.store(Q + row * K + k, q.to(tl.int8), k < K)
        g = (part * cols + k0) // GROUP + tl.arange(0, BK // GROUP)
        group_sum = tl.sum(tl.reshape(q.to(tl.int32), (BK // GROUP, GROUP)), 1)
        tl.store(GS + row * (K // GROUP) + g, group_sum, g < K // GROUP)
