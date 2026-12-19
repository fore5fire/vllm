# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools

import torch
from torch._subclasses.fake_tensor import FakeTensor

from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def moe_fused_mul_sum_kernel(
    inputs_ptr,
    topk_weights_ptr,
    outputs_ptr,
    top_ids_ptr,
    expert_map_ptr,
    num_valid_tokens_ptr,
    has_topk_ids: tl.constexpr,
    has_expert_map: tl.constexpr,
    has_num_valid: tl.constexpr,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Each CTA owns one token row (SPLIT_K=False) or one (token, k_tile) slice
    # (SPLIT_K=True, used for small-M decode so multiple SMs work in parallel).
    pid_m = tl.program_id(0)
    if has_num_valid and pid_m >= tl.load(num_valid_tokens_ptr).to(tl.int32):
        return
    w_row = topk_weights_ptr + pid_m * top_k

    takes = ()
    weights = ()
    if has_topk_ids:
        any_valid = 0
        for n in tl.static_range(top_k):
            id_val = tl.load(top_ids_ptr + pid_m * top_k + n)
            valid = id_val >= 0
            any_valid += valid.to(tl.int32)
            take = valid
            if has_expert_map:
                local_id = tl.load(expert_map_ptr + tl.where(valid, id_val, 0))
                take = valid & (local_id >= 0)
            takes += (take,)  # type: ignore[assignment]
            w_val = tl.where(take, tl.load(w_row + n).to(tl.float32), 0.0)
            weights += (w_val,)  # type: ignore[assignment]
        # All-padding rows early-return untouched (decode contract past num_recv).
        if any_valid == 0:
            return
    else:
        for n in tl.static_range(top_k):
            takes += (True,)  # type: ignore[assignment]
            weights += (tl.load(w_row + n).to(tl.float32),)  # type: ignore[assignment]

    pid_m64 = pid_m.to(tl.int64)
    stride_m: tl.constexpr = top_k * hidden_size
    a_row = inputs_ptr + pid_m64 * stride_m
    out_row = outputs_ptr + pid_m64 * hidden_size

    if SPLIT_K:
        pid_k = tl.program_id(1)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        kmask = offs_k < hidden_size
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for n in tl.static_range(top_k):
            # Predicated load keeps all top_k loads in one basic block so ptxas
            # pipelines them in flight; takes[n]=False predicates off the load
            # so skipped/uninitialized workspace slots are never read.
            load_mask = kmask & takes[n] if has_topk_ids else kmask
            a = tl.load(a_row + n * hidden_size + offs_k, mask=load_mask, other=0.0)
            acc += a.to(tl.float32) * weights[n]
        tl.store(out_row + offs_k, acc.to(outputs_ptr.dtype.element_ty), mask=kmask)
    else:
        n_tiles: tl.constexpr = (hidden_size + BLOCK_K - 1) // BLOCK_K
        for t in tl.range(0, n_tiles):
            offs_k = t * BLOCK_K + tl.arange(0, BLOCK_K)
            kmask = offs_k < hidden_size
            acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for n in tl.static_range(top_k):
                load_mask = kmask & takes[n] if has_topk_ids else kmask
                a = tl.load(
                    a_row + n * hidden_size + offs_k, mask=load_mask, other=0.0
                )
                acc += a.to(tl.float32) * weights[n]
            tl.store(
                out_row + offs_k, acc.to(outputs_ptr.dtype.element_ty), mask=kmask
            )


@triton.jit(do_not_specialize=["rms_norm_eps"])
def moe_fused_mul_sum_rms_norm_kernel(
    inputs_ptr,
    topk_weights_ptr,
    outputs_ptr,
    top_ids_ptr,
    expert_map_ptr,
    num_valid_tokens_ptr,
    rms_norm_weight_ptr,
    rms_norm_eps,
    has_topk_ids: tl.constexpr,
    has_expert_map: tl.constexpr,
    has_num_valid: tl.constexpr,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused weighted top-k sum + RMSNorm in a single pass.

    Preserves the BF16/FP16 rounding point between `moe_fused_mul_sum` and
    `RMSNorm` (`acc.to(out_dtype).to(fp32)` before variance & rsqrt). Because
    the sum of squares is reduced in Triton's warp order rather than C++ CUB's
    order, results are within 1 BF16/FP16 ULP of separate `moe_fused_mul_sum` +
    `RMSNorm` (not bit-identical).
    """
    pid_m = tl.program_id(0)
    if has_num_valid and pid_m >= tl.load(num_valid_tokens_ptr).to(tl.int32):
        return
    w_row = topk_weights_ptr + pid_m * top_k

    takes = ()
    weights = ()
    if has_topk_ids:
        any_valid = 0
        for n in tl.static_range(top_k):
            id_val = tl.load(top_ids_ptr + pid_m * top_k + n)
            valid = id_val >= 0
            any_valid += valid.to(tl.int32)
            take = valid
            if has_expert_map:
                local_id = tl.load(expert_map_ptr + tl.where(valid, id_val, 0))
                take = valid & (local_id >= 0)
            takes += (take,)  # type: ignore[assignment]
            w_val = tl.where(take, tl.load(w_row + n).to(tl.float32), 0.0)
            weights += (w_val,)  # type: ignore[assignment]
        if any_valid == 0:
            return
    else:
        for n in tl.static_range(top_k):
            takes += (True,)  # type: ignore[assignment]
            weights += (tl.load(w_row + n).to(tl.float32),)  # type: ignore[assignment]

    pid_m64 = pid_m.to(tl.int64)
    stride_m: tl.constexpr = top_k * hidden_size
    a_row = inputs_ptr + pid_m64 * stride_m
    out_row = outputs_ptr + pid_m64 * hidden_size

    offs_k = tl.arange(0, BLOCK_K)
    kmask = offs_k < hidden_size
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for n in tl.static_range(top_k):
        load_mask = kmask & takes[n] if has_topk_ids else kmask
        a = tl.load(a_row + n * hidden_size + offs_k, mask=load_mask, other=0.0)
        acc += a.to(tl.float32) * weights[n]

    # Issue RMSNorm weight load before reduction so L1/L2 latency overlaps with
    # the cross-warp sum and rsqrt.
    norm_w = tl.load(rms_norm_weight_ptr + offs_k, mask=kmask, other=0.0).to(
        tl.float32
    )

    out_dtype = outputs_ptr.dtype.element_ty
    x = acc.to(out_dtype).to(tl.float32)
    x = tl.where(kmask, x, 0.0)
    variance = tldevice.div_rn(
        tl.sum(x * x, axis=0), tl.full([], hidden_size, tl.float32)
    )
    rstd = tldevice.rsqrt(variance + rms_norm_eps)
    out = (x * rstd * norm_w).to(out_dtype)
    tl.store(out_row + offs_k, out, mask=kmask)


@functools.cache
def _heuristic_config(
    hidden_size: int,
    element_size: int,
    device_index: int = 0,
    small_m: bool = False,
):
    is_fp32 = element_size > 2
    split_k = False
    if (
        not is_fp32
        and small_m
        and hidden_size >= 512
        and hidden_size % 256 == 0
        and current_platform.is_cuda()
    ):
        # For small-M decode (e.g. M=1..32, H=768), splitting K into 256-wide
        # 1-warp CTAs avoids the hidden_size < 1024 cliff, gives 100% active
        # lanes with 128-bit ld.global.v4, and spreads work across 3x SMs.
        return 256, 1, 1, True

    max_block_k = 256 if is_fp32 else 1024
    num_warps = 4
    if not is_fp32 and hidden_size >= 1024 and current_platform.is_cuda():
        capability = current_platform.get_device_capability(device_index)
        if capability is not None and capability >= (7, 5):
            # Larger tiles reduce the serial hidden-dimension loop.
            max_block_k = 4096
            num_warps = 8 if capability == (7, 5) else 16
    BLOCK_K = max(128, min(triton.next_power_of_2(hidden_size), max_block_k))
    if not is_fp32 and BLOCK_K <= 256:
        num_warps = 2
    num_stages = 1 if hidden_size <= BLOCK_K else 3
    return BLOCK_K, num_warps, num_stages, split_k


_WARMED_SPLIT_K_KEYS: set[
    tuple[int, torch.dtype, torch.dtype, torch.dtype, int, int, bool, bool, bool]
] = set()


@functools.cache
def _rms_norm_heuristic_config(hidden_size: int):
    BLOCK_K = max(128, triton.next_power_of_2(hidden_size))
    if BLOCK_K <= 256:
        num_warps = 2
    elif BLOCK_K <= 1024:
        # 128 threads -> 8 bf16/thread (128-bit ld.global.v4) with fast 4-warp
        # cross-warp variance reduction.
        num_warps = 4
    elif BLOCK_K <= 2048:
        num_warps = 8
    else:
        num_warps = 8
    return BLOCK_K, num_warps


def moe_fused_mul_sum(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    outputs: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    rms_norm_weight: torch.Tensor | None = None,
    rms_norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Fused kernel for MoE (Mixture of Experts) to perform weighted summation
    of expert outputs, with optional fused post-sum RMSNorm.

    Args:
        inputs: The output from experts.
            Shape: (num_tokens, top_k, hidden_size).
        topk_weights: The weights assigned to each expert for each token.
            Shape: (num_tokens, top_k).
        outputs: Optional pre-allocated output tensor.
            Shape: (num_tokens, hidden_size).
        topk_ids: Optional indices of the top-k experts. Shape:
            (num_tokens, top_k). A value of -1 marks a slot the expert GEMM
            skipped; those slots are excluded from the sum. When provided, rows
            with all top ids < 0 (worst-case padding) are skipped and their
            output rows left untouched. Required when `expert_map` is provided.
        expert_map: Optional mapping for Expert Parallelism. A value < 0
            indicates an invalid token/expert pair that will be skipped. Only
            needed when `topk_ids` may contain non-local expert ids; if every
            non-(-1) id is already a local expert, leave it None to skip the
            redundant per-slot lookup.
        num_valid_tokens: Optional device scalar (1-element tensor) holding the
            number of real token rows (num_recv for a decode dispatch). When
            provided, rows past it are left untouched, so the static cudagraph
            grid never sums stale padding rows. Pass the token count, not
            token*top_k.
        rms_norm_weight: Optional 1D RMSNorm weight tensor of shape
            `(hidden_size,)` and matching `outputs.dtype`. When provided,
            applies RMSNorm in registers after rounding the weighted sum to
            `outputs.dtype`, matching separate `moe_fused_mul_sum` + `RMSNorm`.
        rms_norm_eps: Epsilon for optional fused RMSNorm.

    Returns:
        The fused weighted sum (and optional RMSNorm) of expert outputs.
        Shape: (num_tokens, hidden_size).

    """
    assert inputs.ndim == 3
    assert topk_weights.ndim == 2
    assert inputs.is_contiguous()
    assert topk_weights.is_contiguous()
    assert inputs.dtype in (torch.float32, torch.float16, torch.bfloat16)
    assert topk_weights.dtype in (torch.float32, torch.float16, torch.bfloat16)

    num_tokens, top_k, hidden_size = inputs.shape
    output_shape = (num_tokens, hidden_size)
    if outputs is None:
        outputs = torch.empty(output_shape, dtype=inputs.dtype, device=inputs.device)

    assert outputs.shape == output_shape
    assert topk_weights.shape == (num_tokens, top_k)
    assert expert_map is None or topk_ids is not None, (
        "topk_ids is required to interpret expert_map"
    )
    if topk_ids is not None:
        assert topk_ids.shape == (num_tokens, top_k)
        assert topk_ids.is_contiguous()
        assert topk_ids.dtype in (torch.int32, torch.int64)
    if rms_norm_weight is not None:
        assert rms_norm_weight.shape == (hidden_size,)
        assert rms_norm_weight.is_contiguous()
        assert rms_norm_weight.dtype == outputs.dtype
        assert hidden_size <= 4096, (
            f"Fused RMSNorm requires hidden_size <= 4096, got {hidden_size}"
        )

    if not isinstance(inputs, FakeTensor) and num_tokens > 0:
        if rms_norm_weight is not None:
            BLOCK_K, num_warps = _rms_norm_heuristic_config(hidden_size)
            moe_fused_mul_sum_rms_norm_kernel[(num_tokens,)](
                inputs,
                topk_weights,
                outputs,
                topk_ids,
                expert_map,
                num_valid_tokens,
                rms_norm_weight,
                float(rms_norm_eps),
                topk_ids is not None,
                expert_map is not None,
                num_valid_tokens is not None,
                top_k,
                hidden_size,
                BLOCK_K,
                num_warps=num_warps,
                num_stages=1,
            )
        else:
            dev_idx = inputs.device.index or 0
            split_k_key = (
                dev_idx,
                inputs.dtype,
                topk_weights.dtype,
                outputs.dtype,
                top_k,
                hidden_size,
                topk_ids is not None,
                expert_map is not None,
                num_valid_tokens is not None,
            )
            capturing = inputs.is_cuda and torch.cuda.is_current_stream_capturing()
            # Pre-warm the small-M SPLIT_K=True variant on the first eager call
            # (e.g. profile_run at large M) so VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME
            # never JIT-compiles SPLIT_K=True inside CUDA graph capture.
            if (
                inputs.is_cuda
                and not capturing
                and inputs.element_size() <= 2
                and hidden_size >= 512
                and hidden_size % 256 == 0
                and num_tokens > 64
                and split_k_key not in _WARMED_SPLIT_K_KEYS
            ):
                dummy_out = torch.empty(
                    (1, hidden_size), dtype=outputs.dtype, device=inputs.device
                )
                moe_fused_mul_sum_kernel[(1, hidden_size // 256)](
                    inputs,
                    topk_weights,
                    dummy_out,
                    topk_ids,
                    expert_map,
                    num_valid_tokens,
                    topk_ids is not None,
                    expert_map is not None,
                    num_valid_tokens is not None,
                    top_k,
                    hidden_size,
                    256,
                    True,
                    num_warps=1,
                    num_stages=1,
                )
                _WARMED_SPLIT_K_KEYS.add(split_k_key)

            want_small_m = num_tokens <= 64 and (
                not capturing or split_k_key in _WARMED_SPLIT_K_KEYS
            )
            BLOCK_K, num_warps, num_stages, split_k = _heuristic_config(
                hidden_size,
                inputs.element_size(),
                dev_idx,
                small_m=want_small_m,
            )
            if split_k and not capturing:
                _WARMED_SPLIT_K_KEYS.add(split_k_key)
            grid = (
                (num_tokens, triton.cdiv(hidden_size, BLOCK_K))
                if split_k
                else (num_tokens,)
            )
            moe_fused_mul_sum_kernel[grid](
                inputs,
                topk_weights,
                outputs,
                topk_ids,
                expert_map,
                num_valid_tokens,
                topk_ids is not None,
                expert_map is not None,
                num_valid_tokens is not None,
                top_k,
                hidden_size,
                BLOCK_K,
                split_k,
                num_warps=num_warps,
                num_stages=num_stages,
            )

    return outputs
