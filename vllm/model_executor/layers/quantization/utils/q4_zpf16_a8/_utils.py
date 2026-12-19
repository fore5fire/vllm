# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in this directory (LICENSE.executorch).
#
# Ported from ExecuTorch 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574
# backends/cuda/triton/kernels/quantized_gemm_utils.py: the @triton.jit kernels and tile tables
# are unchanged; ExecuTorch's AOTI op registration and autotune launchers are
# replaced by vLLM's dispatch in q4_zpf16_a8/dispatch.py.
"""DP4A and the deterministic split-K reduce shared by the q4_zpf16_a8 kernels."""

import torch
import triton
import triton.language as tl

# Fixed when this module is imported, never by querying the driver while a
# kernel compiles: Inductor compiles in forked subprocesses that cannot
# initialize CUDA. Inductor inlines the value into the kernel source it builds.
_IS_HIP = tl.constexpr(torch.version.hip is not None)


# Split-K values each launch function times during AOTI compile
# (@autotune_launch_param); outside it, the first one is used.
SPLIT_K_CANDIDATES = (1, 2, 4, 8, 16)


@triton.jit
def _dp4a_u8_s8_ptx(a, b, acc):
    return tl.inline_asm_elementwise(
        asm="dp4a.u32.s32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[a, b, acc],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dp4a_u8_s8_portable(a, b, acc):
    """acc + sum over the four bytes of unsigned(a) * signed(b), like dp4a.u32.s32."""
    a = a.to(tl.uint32, bitcast=True)
    b = b.to(tl.int32, bitcast=True)
    acc += (a & 0xFF).to(tl.int32) * ((b << 24) >> 24)
    acc += ((a >> 8) & 0xFF).to(tl.int32) * ((b << 16) >> 24)
    acc += ((a >> 16) & 0xFF).to(tl.int32) * ((b << 8) >> 24)
    acc += (a >> 24).to(tl.int32) * (b >> 24)
    return acc


@triton.jit
def _dp4a_u8_s8(a, b, acc):
    if _IS_HIP:
        return _dp4a_u8_s8_portable(a, b, acc)
    else:
        return _dp4a_u8_s8_ptx(a, b, acc)


@triton.jit
def _splitk_reduce_kernel(
    partial,
    out,
    M,
    N: tl.constexpr,
    stride_ps: tl.constexpr,
    stride_pm: tl.constexpr,
    stride_pn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for split_id in range(SPLIT_K):
        acc += tl.load(
            partial
            + split_id * stride_ps
            + offs_m[:, None] * stride_pm
            + offs_n[None, :] * stride_pn,
            mask=mask,
            other=0.0,
        )
    tl.store(
        out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc.to(tl.bfloat16),
        mask=mask,
    )
