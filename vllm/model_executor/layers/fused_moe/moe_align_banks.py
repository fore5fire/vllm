# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`moe_align_block_size(..., expert_map, ignore_invalid_experts=True)` for
both banks of a MoE layer split between GPU and host memory (expert_banks.py)
in one launch.

vLLM aligns each bank with two kernels (count, then sort), so a two-bank layer
runs four small kernels between the router's top-k and the first expert GEMM,
~16 us on A100 on every decode step's critical path; this one takes 7-9 us.
Slots of an expert keep their slot order (the CUDA kernel's order is whatever
its atomics give; the expert GEMMs do not depend on it).
"""

import torch

from vllm.triton_utils import tl, triton

# Slots (tokens x top_k) the fused align takes in one program.
ALIGN_MAX_SLOTS = 256


@triton.jit
def _align_two_banks_kernel(
    ids_ptr, map0_ptr, map1_ptr, offs_ptr,
    sorted0_ptr, sorted1_ptr, eids0_ptr, eids1_ptr, post0_ptr, post1_ptr,
    S, CAP, NBLK, E,
    BLOCK: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_E: tl.constexpr,
    MAX_BLOCKS_PER_EXPERT: tl.constexpr,
):  # fmt: skip
    bank = tl.program_id(0)
    if bank == 0:
        map_ptr, sorted_ptr, eids_ptr, post_ptr = (
            map0_ptr, sorted0_ptr, eids0_ptr, post0_ptr
        )  # fmt: skip
    else:
        map_ptr, sorted_ptr, eids_ptr, post_ptr = (
            map1_ptr, sorted1_ptr, eids1_ptr, post1_ptr
        )  # fmt: skip
    starts_ptr = offs_ptr + bank * 2 * BLOCK_E
    firsts_ptr = starts_ptr + BLOCK_E

    s = tl.arange(0, BLOCK_S)
    smask = s < S
    gid = tl.load(ids_ptr + s, mask=smask, other=-1)
    # Ids outside the experts (padding rows of warmup and capture runs) route
    # nowhere.
    gvalid = smask & (gid >= 0) & (gid < E)
    loc = tl.load(map_ptr + gid, mask=gvalid, other=-1)
    valid = smask & (loc >= 0)
    # The last bin collects the slots of the other bank and padding.
    loc = tl.where(valid, loc, BLOCK_E - 1)

    e = tl.arange(0, BLOCK_E)
    counts = tl.histogram(loc, BLOCK_E)
    counts = tl.where(e == BLOCK_E - 1, 0, counts)
    padded = (counts + BLOCK - 1) // BLOCK * BLOCK
    starts = tl.cumsum(padded, axis=0) - padded
    firsts = tl.cumsum(counts, axis=0) - counts
    tl.store(starts_ptr + e, starts)
    tl.store(firsts_ptr + e, firsts)

    # Padding rows hold the slot count (no such slot).
    for r0 in range(0, CAP, BLOCK_S):
        r = r0 + s
        tl.store(sorted_ptr + r, S, mask=r < CAP)
    tl.debug_barrier()

    # Slots ordered by (expert, slot): the i-th slot of an expert goes to its
    # expert's first row + i.
    keys = tl.sort(loc * BLOCK_S + s)
    key_e = keys // BLOCK_S
    key_s = keys % BLOCK_S
    kvalid = key_e < BLOCK_E - 1
    start = tl.load(starts_ptr + key_e, mask=kvalid, other=0)
    first = tl.load(firsts_ptr + key_e, mask=kvalid, other=0)
    dst = start + (s - first)
    tl.store(sorted_ptr + dst, key_s, mask=kvalid & (dst < CAP))

    # Expert of every block.
    first_block = starts // BLOCK
    nblocks = padded // BLOCK
    for t in range(MAX_BLOCKS_PER_EXPERT):
        tl.store(eids_ptr + first_block + t, e,
                 mask=(t < nblocks) & (first_block + t < NBLK))  # fmt: skip
    tl.store(post_ptr, tl.sum(padded, axis=0))


def align_capacity(slots: int, num_experts: int, block: int) -> int:
    """moe_align_block_size's sorted_token_ids length for these sizes."""
    cap = slots + num_experts * (block - 1)
    if slots < num_experts:
        cap = min(slots * block, cap)
    return cap


def align_two_banks(
    topk_ids: torch.Tensor,
    block: int,
    num_experts: int,
    map0: torch.Tensor,
    map1: torch.Tensor,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """(sorted_token_ids, expert_ids, num_tokens_post_padded) of both banks.
    Every store is bounded by its output's size, and ids outside the experts
    route nowhere, so inputs of dummy runs cannot fault."""
    ids = topk_ids.reshape(-1)
    S = ids.numel()
    assert S <= ALIGN_MAX_SLOTS
    cap = align_capacity(S, num_experts, block)
    nblk = triton.cdiv(cap, block)
    dev = ids.device
    sorted0 = torch.empty((cap,), dtype=torch.int32, device=dev)
    sorted1 = torch.empty((cap,), dtype=torch.int32, device=dev)
    eids0 = torch.zeros((nblk,), dtype=torch.int32, device=dev)
    eids1 = torch.zeros((nblk,), dtype=torch.int32, device=dev)
    post0 = torch.empty((1,), dtype=torch.int32, device=dev)
    post1 = torch.empty((1,), dtype=torch.int32, device=dev)
    block_e = triton.next_power_of_2(num_experts + 1)
    offsets = torch.empty((4 * block_e,), dtype=torch.int32, device=dev)
    _align_two_banks_kernel[(2,)](
        ids, map0, map1, offsets,
        sorted0, sorted1, eids0, eids1, post0, post1,
        S, cap, nblk, num_experts,
        BLOCK=block, BLOCK_S=max(32, triton.next_power_of_2(S)),
        BLOCK_E=block_e, MAX_BLOCKS_PER_EXPERT=triton.cdiv(S, block),
        num_warps=4,
    )  # fmt: skip
    return (sorted0, eids0, post0), (sorted1, eids1, post1)
