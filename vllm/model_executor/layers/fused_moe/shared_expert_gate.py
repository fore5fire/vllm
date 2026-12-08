# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused shared-expert output gate: out *= sigmoid(x @ w_gate).

Qwen-style MoE blocks gate the shared expert's output with a one-unit
projection of the block input. Unfused that is a [hidden -> 1] GEMM, a sigmoid
and a multiply: three launches for one dot product per token. One program per
token does all three in FP32 and rounds once.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _sigmoid_gate_mul_kernel(
    x_ptr,
    x_stride,
    w_ptr,
    out_ptr,
    out_stride,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.sigmoid(tl.sum(x * w, axis=0))
    o = tl.load(out_ptr + row * out_stride + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * out_stride + cols, (o * g).to(out_ptr.dtype.element_ty), mask=mask)


def sigmoid_gate_mul_(x: torch.Tensor, w_gate: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """In place: out[t] *= sigmoid(dot(x[t], w_gate)). x and out are [T, H], w_gate [H]."""
    assert x.dim() == 2 and out.shape == x.shape and w_gate.numel() == x.shape[1]
    assert x.stride(-1) == 1 and out.stride(-1) == 1
    t, h = x.shape
    if t:
        _sigmoid_gate_mul_kernel[(t,)](
            x, x.stride(0), w_gate.reshape(-1), out, out.stride(0),
            H=h, BLOCK=triton.next_power_of_2(h),
        )
    return out
