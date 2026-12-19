# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Literal, overload

import torch
from torch._subclasses.fake_tensor import FakeTensor

from vllm import _custom_ops as ops
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up

# Maximum flattened route count (num_tokens * top_k) handled by the single-CTA
# bitonic-sort Triton alignment kernel. Covers M=1..16 at top_k=10 (A100 ab_moe
# measured 31 calls @ block_size=8: 4 rows 181->78 us, 8 rows 174->93 us,
# 16 rows 186->128 us; at 32 rows P=512 is slower than C++ 192->291 us).
_SMALL_ALIGN_MAX_NUMEL = 160
_SMALL_ALIGN_MAX_EXPERTS = 32767  # 0x7FFF sentinel leaves bits [30:16] for e
_SMALL_ALIGN_POW2S = (16, 32, 64, 128, 256)
# Cache of warmed (device_index, topk_dtype, block_size, has_em, ret_sc) keys
# so VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME never triggers Triton JIT inside
# CUDA graph capture for smaller decode batch sizes or block_size=8.
_WARMED_ALIGN_KEYS: set[tuple[int, torch.dtype, int, bool, bool]] = set()


@triton.jit
def _seg_sum_packed_combine(lhs, rhs):
    """Associative segmented-sum combine on packed `(expert_id << 16) | count`.

    Requires sorted non-negative `expert_id <= 0x7FFF` and `count <= 512`, so
    bit 31 is always 0 and `(lhs ^ rhs) < 65536` iff `lhs` and `rhs` belong to
    the same expert run.
    """
    same = (lhs ^ rhs) < 65536
    return tl.where(same, rhs + (lhs & 0xFFFF), rhs)


@triton.jit(
    do_not_specialize=[
        "numel",
        "num_experts",
        "max_num_tokens_padded",
        "max_num_m_blocks",
    ]
)
def _triton_moe_align_block_size_small_kernel(
    topk_ids_ptr,
    expert_map_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    scatter_idx_ptr,
    numel,
    num_experts,
    max_num_tokens_padded,
    max_num_m_blocks,
    P: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    RETURN_SCATTER_IDX: tl.constexpr,
):
    """Single-CTA Triton `moe_align_block_size` for small `numel <= 160`.

    Replaces the 2-kernel C++ path (`moe_align_block_size_kernel` +
    `count_and_sort_expert_tokens_kernel` + `cumsum_buffer` alloc) with one
    deterministic CTA:
      1. Load `topk_ids` (and optional `expert_map`), write `scatter_idx`.
      2. Pre-fill `sorted_ids[0..max_num_tokens_padded)` with `numel` (issued
         before sort so global writes overlap with register bitonic sort).
      3. Bitonic sort 32-bit packed keys `(expert_id << 16) | route_idx`.
      4. Segmented associative scan gives within-expert rank `rank_in_e`.
      5. `is_block_start = valid & (rank_in_e % BLOCK_SIZE == 0)` uniquely
         identifies every output M-block; `cumsum` gives `block_id` and
         `total_blocks` without ever scanning `num_experts`.
      6. CTA barrier ensures fill precedes scatter; scatter `sorted_ids`,
         write active `expert_ids[0..total_blocks)`, fill trailing
         `expert_ids[total_blocks..max_num_m_blocks)` with `-1`, store
         `num_tokens_post_pad`.
    """
    offs = tl.arange(0, P)
    in_bounds = offs < numel

    # Widen to int64 for range check so out-of-range int64 inputs cannot wrap.
    raw_e64 = tl.load(topk_ids_ptr + offs, mask=in_bounds, other=-1).to(tl.int64)
    valid = in_bounds & (raw_e64 >= 0) & (raw_e64 < num_experts)
    raw_e = tl.where(valid, raw_e64.to(tl.int32), -1)

    if HAS_EXPERT_MAP:
        mapped_e = tl.load(
            expert_map_ptr + tl.where(valid, raw_e, 0),
            mask=valid,
            other=-1,
        ).to(tl.int32)
        e = tl.where(valid, mapped_e, -1)
        valid = valid & (e >= 0)
    else:
        e = raw_e

    if RETURN_SCATTER_IDX:
        tl.store(scatter_idx_ptr + offs, tl.where(valid, offs, -1), mask=in_bounds)

    # Issue sorted_ids padding fill before the sort so stores drain while
    # the bitonic sort and scans run in registers / warp shuffles.
    fill_base = 0
    while fill_base < max_num_tokens_padded:
        f_offs = fill_base + offs
        tl.store(
            sorted_ids_ptr + f_offs,
            numel,
            mask=f_offs < max_num_tokens_padded,
        )
        fill_base += P

    # Pack valid (expert_id, route_idx) into non-negative int32; invalid -> INT32_MAX.
    sentinel_key: tl.constexpr = 0x7FFFFFFF
    key = tl.where(valid, (e << 16) | offs, sentinel_key)

    sorted_key = tl.sort(key, dim=0)
    sorted_valid = sorted_key != sentinel_key
    sorted_e = sorted_key >> 16
    sorted_route = sorted_key & 0xFFFF

    # Segmented prefix count within each expert run -> 0-based rank_in_e.
    packed_run = (sorted_e << 16) | 1
    scanned = tl.associative_scan(
        packed_run, axis=0, combine_fn=_seg_sum_packed_combine
    )
    rank_in_e = (scanned & 0xFFFF) - 1

    pos_in_block = rank_in_e % BLOCK_SIZE
    is_block_start = (sorted_valid & (pos_in_block == 0)).to(tl.int32)
    block_id = tl.cumsum(is_block_start, axis=0) - 1
    total_blocks = tl.sum(is_block_start, axis=0)
    out_pos = block_id * BLOCK_SIZE + pos_in_block

    # CTA-scope barrier guarantees every fill store completes before any lane
    # scatters a valid route index into sorted_ids.
    tl.debug_barrier()

    tl.store(sorted_ids_ptr + out_pos, sorted_route, mask=sorted_valid)
    tl.store(expert_ids_ptr + block_id, sorted_e, mask=is_block_start != 0)
    tl.store(
        num_tokens_post_pad_ptr + offs,
        total_blocks * BLOCK_SIZE,
        mask=offs == 0,
    )

    # Fill inactive trailing expert_ids [total_blocks, max_num_m_blocks) with -1.
    e_fill_base = total_blocks
    while e_fill_base < max_num_m_blocks:
        e_offs = e_fill_base + offs
        tl.store(
            expert_ids_ptr + e_offs,
            -1,
            mask=e_offs < max_num_m_blocks,
        )
        e_fill_base += P


def _warm_align_small_kernels(
    device: torch.device,
    topk_dtype: torch.dtype,
    block_size: int,
    has_expert_map: bool,
    return_scatter_idx: bool,
) -> None:
    """Pre-compile all P in (16..256) eagerly before CUDA graph capture.

    Under VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME, only the widest batch size
    (which often has numel > 160 and block_size = 64) runs eagerly before
    smaller decode graphs (block_size = 8, P = 16..256) are captured.
    """
    dev_idx = device.index or 0
    block_sizes = {block_size, 8, 16} if block_size in (8, 16, 32, 64) else {block_size}
    missing = [
        bs
        for bs in sorted(block_sizes)
        if (dev_idx, topk_dtype, bs, has_expert_map, return_scatter_idx)
        not in _WARMED_ALIGN_KEYS
    ]
    if not missing:
        return
    # Tiny 16-element dummy buffers (all 256B-aligned from caching allocator).
    dummy_ids = torch.zeros((16,), dtype=topk_dtype, device=device)
    dummy_em = torch.zeros((16,), dtype=torch.int32, device=device)
    dummy_s = torch.empty((max(64, max(missing)),), dtype=torch.int32, device=device)
    dummy_e = torch.empty((8,), dtype=torch.int32, device=device)
    dummy_n = torch.empty((1,), dtype=torch.int32, device=device)
    dummy_sc = torch.empty((16, 1), dtype=torch.int32, device=device)
    for bs in missing:
        for P in _SMALL_ALIGN_POW2S:
            _triton_moe_align_block_size_small_kernel[(1,)](
                dummy_ids,
                dummy_em if has_expert_map else dummy_ids,
                dummy_s,
                dummy_e,
                dummy_n,
                dummy_sc if return_scatter_idx else dummy_s,
                1,
                16,
                bs,
                1,
                P=P,
                BLOCK_SIZE=bs,
                HAS_EXPERT_MAP=has_expert_map,
                RETURN_SCATTER_IDX=return_scatter_idx,
                num_warps=1,
                num_stages=1,
            )
        _WARMED_ALIGN_KEYS.add(
            (dev_idx, topk_dtype, bs, has_expert_map, return_scatter_idx)
        )


def _triton_moe_align_block_size_small(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    expert_map: torch.Tensor | None,
    scatter_idx: torch.Tensor | None,
) -> None:
    numel = topk_ids.numel()
    P = max(16, triton.next_power_of_2(numel))
    # Single-CTA kernel: keeping all P <= 256 inside 1 warp avoids cross-warp
    # bar.syncs (ptxas sm_80: 0/0 spills, 1 bar for P<=128, 6 bars for P=256).
    num_warps = 1

    has_expert_map = expert_map is not None
    return_scatter_idx = scatter_idx is not None

    _triton_moe_align_block_size_small_kernel[(1,)](
        topk_ids,
        expert_map if has_expert_map else topk_ids,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        scatter_idx if return_scatter_idx else sorted_ids,
        numel,
        num_experts,
        sorted_ids.size(0),
        expert_ids.size(0),
        P=P,
        BLOCK_SIZE=block_size,
        HAS_EXPERT_MAP=has_expert_map,
        RETURN_SCATTER_IDX=return_scatter_idx,
        num_warps=num_warps,
        num_stages=1,
    )


@overload
def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
    *,
    return_scatter_idx: Literal[False] = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


@overload
def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
    *,
    return_scatter_idx: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...


@overload
def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
    *,
    return_scatter_idx: bool,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
): ...


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
    return_scatter_idx: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Aligns the token distribution across experts to be compatible with block
    size for matrix multiplication.

    Note: In the case of expert_parallel, moe_align_block_size initially
    considers all experts as valid and aligns all tokens appropriately.
    Before the function returns it marks the experts_ids that are not in
    the current GPU rank as -1 so the MoE matmuls could skip those blocks.
    This requires the num_experts input arg to be the num global experts.

    Args:
        topk_ids: A tensor of shape [total_tokens, top_k] representing the
            top-k expert indices for each token.
        block_size: The block size used in block matrix multiplication.
        num_experts: The total number of experts.
        expert_map: A tensor of shape [num_experts] that maps the expert index
            from the global space to the local index space of the current
            expert parallel shard. If the expert is not in the current expert
            parallel shard, the mapping is set to -1.
        pad_sorted_ids: A flag indicating whether the sorted_token_ids length
            should be padded to a multiple of block_size,
        ignore_invalid_experts: A flag indicating whether to ignore invalid
            experts. When False, all expert_ids in topk_ids will participate in
            counting and ranking, but invalid experts in expert_ids will be marked
            as -1. When True, all invalid expert_ids in topk_ids will be ignored
            and will not participate in counting or ranking, and there will be no
            -1 in expert_ids.
        return_scatter_idx: Whether to additionally return a masked identity
            mapping for the original routed rows.

    Returns:
    - sorted_token_ids: A tensor containing the sorted token indices according
        to their allocated expert.
    - expert_ids: A tensor indicating the assigned expert index for each block.
    - num_tokens_post_padded: The total number of tokens after padding,
        ensuring divisibility by block_size.
    - scatter_idx: Only returned when return_scatter_idx=True. An int32 tensor
        shaped [topk_ids.numel(), 1], containing the original routed row index
        for valid routes and -1 otherwise. With expert_map, this requires
        ignore_invalid_experts=True.

    This function pads the number of tokens that each expert needs to process
    so that it is divisible by block_size.
    Padding ensures that during block matrix multiplication, the dimensions
    align correctly.

    Example:
    Given topk_ids = [[2, 3, 4], [1, 2, 4], [1, 3, 4], [1, 2, 3]],
    block_size = 4, and num_experts = 4:
    - We initially have 12 tokens (after repeating 'top_k' times) and 4 experts,
        with each expert needing to process 3 tokens.
    - As block_size is 4, we pad 1 token for each expert.
    - First, flatten topk_ids to [2, 3, 4, 1, 2, 4, 1, 3, 4, 1, 2, 3].
    - Then append padding tokens [12, 12, 12, 12] for each block.
    - After sorting by expert index, we obtain token_ids
        [3, 6, 9, 12, 0, 4, 10, 12, 1, 7, 11, 12, 2, 5, 8, 12].
        Tokens 12 are non-existent (padding) and are ignored in
        the subsequent matrix multiplication.
    - The padding ensures that the total number of tokens is now divisible
        by block_size for proper block matrix operations.

    """
    if return_scatter_idx and expert_map is not None and not ignore_invalid_experts:
        raise ValueError("scatter_idx with expert_map requires ignore_invalid_experts")
    scatter_idx = None
    if return_scatter_idx:
        scatter_idx = torch.empty(
            (topk_ids.numel(), 1),
            dtype=torch.int32,
            device=topk_ids.device,
        )
    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_num_tokens_padded = round_up(max_num_tokens_padded, block_size)
    if topk_ids.numel() < num_experts:
        max_num_tokens_padded = min(
            topk_ids.numel() * block_size, max_num_tokens_padded
        )
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device=topk_ids.device)

    numel = topk_ids.numel()
    eff_expert_map = expert_map if ignore_invalid_experts else None
    is_real_cuda = (
        topk_ids.is_cuda
        and not isinstance(topk_ids, FakeTensor)
        and topk_ids.is_contiguous()
        and topk_ids.dtype in (torch.int32, torch.int64)
        and block_size >= 1
        and (eff_expert_map is None or eff_expert_map.is_contiguous())
    )
    align_key = (
        (topk_ids.device.index or 0, topk_ids.dtype, block_size, eff_expert_map is not None, scatter_idx is not None)
        if is_real_cuda
        else None
    )
    if (
        is_real_cuda
        and align_key not in _WARMED_ALIGN_KEYS
        and not torch.cuda.is_current_stream_capturing()
    ):
        _warm_align_small_kernels(
            topk_ids.device,
            topk_ids.dtype,
            block_size,
            eff_expert_map is not None,
            scatter_idx is not None,
        )

    if (
        is_real_cuda
        and 0 < numel <= _SMALL_ALIGN_MAX_NUMEL
        and 0 < num_experts <= _SMALL_ALIGN_MAX_EXPERTS
        and (
            align_key in _WARMED_ALIGN_KEYS
            or not torch.cuda.is_current_stream_capturing()
        )
    ):
        _triton_moe_align_block_size_small(
            topk_ids,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            eff_expert_map,
            scatter_idx,
        )
    else:
        ops.moe_align_block_size(
            topk_ids,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            eff_expert_map,
            scatter_idx,
        )

    if expert_map is not None and not ignore_invalid_experts:
        expert_ids = expert_map[expert_ids]

    if scatter_idx is not None:
        return sorted_ids, expert_ids, num_tokens_post_pad, scatter_idx
    return sorted_ids, expert_ids, num_tokens_post_pad


def batched_moe_align_block_size(
    max_tokens_per_batch: int, block_size: int, expert_num_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Given num_batches, max_tokens_per_batch, block_size and the number of
    valid-tokens in each batch, prepare sorted_token_ids, expert_ids and
    num_tokens_post_pad. sorted_token_ids, expert_ids and num_tokens_post_pad
    have the same semantics as in moe_align_block_size.

    This function is intended to be a drop in replacement for
    moe_align_batch_size for the batched case.

    Args:
        max_tokens_per_batch (int): Number of tokens in each batch (both
            valid and invalid).
        block_size (int): block_size to align the data to.
        expert_num_tokens (torch.Tensor): expert_num_tokens[i], indicates
            the number of valid tokens in batch i.

    Returns:
    - sorted_token_ids (torch.Tensor): Torch tensor of size
        (num_batches * max_tokens_per_batch) indicating the token indices for
        that block.
    - expert_ids (torch.Tensor): Torch tensor of size
        ceil((num_batches * max_tokens_per_batch) / block_size) indicating
        what expert to use for each block.
    - num_tokens_post_pad (torch.Tensor): Torch tensor of size 1
        indicating the number of valid blocks with actual data to
        process. This is represented in terms of num tokens.

    Example:
    Let num_batches=5, max_tokens_per_batch=8, block_size=4, and
    expert_num_tokens=[2, 3, 0, 6, 8]. This expert_num_tokens tensor
    indicates that,
     - The first 2 tokens in the 0th batch are valid and the rest 6 are
     invalid (i.e. in the 2D hidden_states tensor of shape,
     [num_batches * max_tokens_per_batch, K], indices 0, 1 are valid)
     - The first 3 tokens in the 1st batch are valid. i.e. indices 8, 9, 10
     - 0 tokens in the 2nd batch are valid
     - first 6 tokens in the  3rd batch are valid. i.e. indices,
     24, 25, 26, 27, 28, 29
     - so on ...

     In this case,
      sorted_token_ids will be [0, 1, 40, 40,
                                8, 9, 10, 40,
                                24, 25, 26, 27,
                                28, 29, 40, 40,
                                32, 33, 34, 35,
                                36, 37, 38, 39,
                                40, 40, 40, 40,
                                (rest all 40, 40, 40, 40)
                                ...]
      Here, 40 represents an invalid index. as there is no token index 40.
      The gemm kernel using this sorted_token_ids is expected to skip the
      gemm computation when it encounters this invalid index.

      expert_ids will be [0, 1, 3, 3, 4, 5, 5, -1, -1, (rest all -1) ...]
      Here, -1 represents an invalid expert. The gemm kernel using this
      expert_ids is expected to skip the gemm computation when it encounters
      an expert of id -1.

      num_tokens_post_pad will be 24 as sorted_token_ids has valid entries
      until 24.

    """
    B = expert_num_tokens.size(0)
    device = expert_num_tokens.device

    # Round up so each batch can be split to blocks evenly.
    max_num_tokens_padded = B * round_up(max_tokens_per_batch, block_size)

    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=device)
    assert max_num_tokens_padded % block_size == 0
    max_num_m_blocks = max_num_tokens_padded // block_size
    expert_ids = torch.empty((max_num_m_blocks,), dtype=torch.int32, device=device)
    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device=device)

    ops.batched_moe_align_block_size(
        max_tokens_per_batch,
        block_size,
        expert_num_tokens,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
    )

    return sorted_ids, expert_ids, num_tokens_post_pad
