# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact decode top-k over FP32 indexer logits with one pass over each row.

1. `_cutoff_kernel` (one program per row) picks a cutoff key from a sample of
   the row so that about `FAST_TOPK_TARGET` positions score at or above it.
2. `_filter_kernel` (rows x programs) streams every row once and gathers the
   positions at or above the cutoff into a dense per-row candidate list.
3. `_select_kernel` (one program per row) finds the exact top-k among the
   candidates by radix select. Rows whose candidates miss the top-k (fewer
   than k) or overflow the list go to `_select_row_kernel`, which selects over
   the whole row, so the cutoff decides only speed, never the result.

Selection uses the key order of the CUDA top-k kernels (`convert_to_uint32_v2`:
NaN above +inf, -0.0 below +0.0). Those kernels admit positions tied at the
k-th key in arbitrary (atomic) order; here the lowest positions win, which is
one of the sets they can return. Rows of at most k positions select 0..len-1
and fill the rest with -1, as they do. Every launch grid depends only on the
logits shape and nothing is read back to the host, so the whole selection can
be captured in a CUDA graph.
"""

import torch

from vllm.triton_utils import tl, triton

# Dense candidate list per row and the cutoff's target survivor count: the
# sampled cutoff misses only when the survivors it admits are off by 2x.
FAST_TOPK_DENSE = 8192
FAST_TOPK_TARGET = 4096
FAST_TOPK_SAMPLES = 16384
# Contiguous positions per cutoff sample. High indexer scores cluster, so long
# runs make neighbouring samples near-duplicates: at 32, ~10% of real 576K-token
# rows drew a cutoff that admitted fewer than k positions and fell back to the
# whole-row select (~1 ms); at 8 none of the same rows did.
_CUTOFF_SEGMENT = 8
# Filter programs interleave a row in segments, so a cluster of high scores
# spreads evenly over the programs' private staging slots.
_STAGING = 16384
_SEGMENT = 128
_SEGMENTS_PER_TILE = 16
_FILTER_TARGET_PROGRAMS = 1024
_COPY_BLOCK = 512
_ROW_BLOCK = 4096
_CUTOFF_WARPS = 16
_FILTER_WARPS = 4
_SELECT_WARPS = 16
_ROW_WARPS = 16

# int32 view of 0xFF800000 (-inf): above it are the non-negative floats and
# the sign-set NaNs.
_NEG_INF_BITS_I32 = tl.constexpr(-8388608)


@triton.jit
def _ordered_key(x):
    """Ordered uint32 key of an FP32 score, as `convert_to_uint32_v2`."""
    bits = x.to(tl.uint32, bitcast=True)
    sbits = x.to(tl.int32, bitcast=True)
    sign = tl.full((), 0x80000000, tl.uint32)
    return tl.where(sbits > _NEG_INF_BITS_I32, bits | sign, ~bits)


@triton.jit
def _row_length(lens_ptr, row, width):
    length = tl.load(lens_ptr + row).to(tl.int32)
    return tl.minimum(tl.maximum(length, 0), width)


@triton.jit
def _radix_largest(keys, valid, k, ROUNDS: tl.constexpr):
    """Radix select of the k-th largest uint32 key, 8 bits per round from the
    top. Returns its top 8 * ROUNDS bits (lower bits zero): at least k valid
    keys are >= the result, and with ROUNDS == 4 it is the k-th key itself."""
    prefix = tl.full((), 0, tl.uint32)
    rem = k
    bins = tl.arange(0, 256)
    for r in tl.static_range(ROUNDS):
        shift = 24 - 8 * r
        if r == 0:
            m = valid
        else:
            m = valid & ((keys >> (shift + 8)) == (prefix >> (shift + 8)))
        h = tl.histogram(((keys >> shift) & 255).to(tl.int32), 256, mask=m)
        at_or_above = tl.sum(h, axis=0) - tl.cumsum(h, axis=0) + h
        b = tl.max(tl.where(at_or_above >= rem, bins, -1), axis=0)
        rem -= tl.sum(tl.where(bins > b, h, 0), axis=0)
        prefix = prefix | (b.to(tl.uint32) << shift)
    return prefix


@triton.jit
def _radix_smallest(vals, valid, k):
    """The k-th smallest of non-negative int32 values, 8 bits per round."""
    prefix = tl.full((), 0, tl.int32)
    rem = k
    bins = tl.arange(0, 256)
    for r in tl.static_range(4):
        shift = 24 - 8 * r
        if r == 0:
            m = valid
        else:
            m = valid & ((vals >> (shift + 8)) == (prefix >> (shift + 8)))
        h = tl.histogram((vals >> shift) & 255, 256, mask=m)
        at_or_below = tl.cumsum(h, axis=0)
        b = tl.min(tl.where(at_or_below >= rem, bins, 256), axis=0)
        rem -= tl.sum(tl.where(bins < b, h, 0), axis=0)
        prefix = prefix | (b << shift)
    return prefix


@triton.jit
def _cutoff_kernel(
    logits_ptr,
    stride,
    lens_ptr,
    cutoff_ptr,
    total_ptr,
    width,
    TARGET: tl.constexpr,
    DENSE: tl.constexpr,
    SAMPLES: tl.constexpr,
    SEGMENT: tl.constexpr,
):
    row = tl.program_id(0)
    length = _row_length(lens_ptr, row, width)
    tl.store(total_ptr + row, 0)
    cutoff = tl.full((), 0, tl.uint32)
    if length > DENSE:
        # Whole segments spread evenly over the row, SEGMENT-aligned so the
        # loads vectorize; a row shorter than the sample is read whole.
        num_segments: tl.constexpr = SAMPLES // SEGMENT
        i = tl.arange(0, SAMPLES)
        step = tl.maximum(length // num_segments // SEGMENT, 1) * SEGMENT
        pos = (i // SEGMENT) * step + (i % SEGMENT)
        valid = pos < length
        x = tl.load(
            logits_ptr + row.to(tl.int64) * stride + pos, mask=valid, other=0.0
        )
        n = tl.sum(valid.to(tl.int32), axis=0)
        rank = tl.maximum((TARGET * n) // length, 1)
        cutoff = _radix_largest(_ordered_key(x), valid, rank, 2)
    tl.store(cutoff_ptr + row, cutoff.to(tl.int32, bitcast=True))


@triton.jit
def _filter_tile(
    x,
    pos,
    hit,
    cutoff,
    staged_key,
    staged_idx,
    used,
    SLOTS: tl.constexpr,
):
    keys = _ordered_key(x)
    hit = hit & (keys >= cutoff)
    slot = used + tl.cumsum(hit.to(tl.int32), axis=0) - 1
    ok = hit & (slot < SLOTS)
    tl.store(staged_key + slot, keys.to(tl.int32, bitcast=True), mask=ok)
    tl.store(staged_idx + slot, pos, mask=ok)
    return used + tl.sum(hit.to(tl.int32), axis=0)


@triton.jit
def _filter_kernel(
    logits_ptr,
    stride,
    lens_ptr,
    cutoff_ptr,
    total_ptr,
    staged_key_ptr,
    staged_idx_ptr,
    dense_key_ptr,
    dense_idx_ptr,
    width,
    K: tl.constexpr,
    PROGRAMS: tl.constexpr,
    STAGING: tl.constexpr,
    DENSE: tl.constexpr,
    SEGMENT: tl.constexpr,
    SEGMENTS_PER_TILE: tl.constexpr,
    COPY_BLOCK: tl.constexpr,
):
    """Program p of a row scans segments p, p + PROGRAMS, ... and stages its
    survivors in its own STAGING // PROGRAMS slots (no atomics in the scan),
    then reserves room in the row's dense list with one atomic and copies
    them there. A program whose survivors overflow its slots pushes the row's
    total past DENSE, which sends the row to the whole-row selection."""
    row = tl.program_id(0)
    p = tl.program_id(1)
    SLOTS: tl.constexpr = STAGING // PROGRAMS
    BLOCK: tl.constexpr = SEGMENT * SEGMENTS_PER_TILE
    SPAN: tl.constexpr = BLOCK * PROGRAMS
    length = _row_length(lens_ptr, row, width)
    if length <= K:
        return
    cutoff = tl.load(cutoff_ptr + row).to(tl.uint32, bitcast=True)
    row_ptr = logits_ptr + row.to(tl.int64) * stride
    region = (row * PROGRAMS + p).to(tl.int64) * SLOTS
    staged_key = staged_key_ptr + region
    staged_idx = staged_idx_ptr + region
    i = tl.arange(0, BLOCK)
    first = ((i // SEGMENT) * PROGRAMS + p) * SEGMENT + i % SEGMENT
    always = tl.full((BLOCK,), 1, tl.int1)
    used = tl.zeros((), tl.int32)
    num_full = length // SPAN
    if num_full > 0:
        # Each full tile's loads are issued before the previous tile is
        # compacted, so the scan stays bandwidth bound.
        x = tl.load(row_ptr + first)
        for t in range(num_full):
            x_next = tl.load(row_ptr + first + tl.minimum(t + 1, num_full - 1) * SPAN)
            used = _filter_tile(
                x, first + t * SPAN, always, cutoff, staged_key, staged_idx, used, SLOTS
            )
            x = x_next
    pos = first + num_full * SPAN
    if num_full * SPAN < length:
        m = pos < length
        x = tl.load(row_ptr + pos, mask=m, other=0.0)
        used = _filter_tile(x, pos, m, cutoff, staged_key, staged_idx, used, SLOTS)
    if used > 0:
        overflow = used > SLOTS
        base = tl.atomic_add(
            total_ptr + row, tl.where(overflow, DENSE + 1, used), sem="relaxed"
        )
        if not overflow:
            # The staged slots were written by other threads of this program.
            tl.debug_barrier()
            dense = row.to(tl.int64) * DENSE + base
            c = tl.arange(0, COPY_BLOCK)
            for j in range(0, used, COPY_BLOCK):
                m = (j + c < used) & (base + j + c < DENSE)
                tl.store(
                    dense_key_ptr + dense + j + c,
                    tl.load(staged_key + j + c, mask=m),
                    mask=m,
                )
                tl.store(
                    dense_idx_ptr + dense + j + c,
                    tl.load(staged_idx + j + c, mask=m),
                    mask=m,
                )


@triton.jit
def _select_kernel(
    lens_ptr,
    total_ptr,
    dense_key_ptr,
    dense_idx_ptr,
    out_ptr,
    out_stride,
    width,
    K: tl.constexpr,
    DENSE: tl.constexpr,
):
    row = tl.program_id(0)
    length = _row_length(lens_ptr, row, width)
    out_row = out_ptr + row.to(tl.int64) * out_stride
    if length <= K:
        kk = tl.arange(0, K)
        tl.store(out_row + kk, tl.where(kk < length, kk, -1))
        return
    total = tl.load(total_ptr + row)
    if (total >= K) & (total <= DENSE):
        c = tl.arange(0, DENSE)
        valid = c < total
        dense = row.to(tl.int64) * DENSE + c
        keys = tl.load(dense_key_ptr + dense, mask=valid, other=0).to(
            tl.uint32, bitcast=True
        )
        t = _radix_largest(keys, valid, K, 4)
        sel = valid & (keys > t)
        tied = valid & (keys == t)
        need = K - tl.sum(sel.to(tl.int32), axis=0)
        idx = tl.load(dense_idx_ptr + dense, mask=valid, other=0)
        if tl.sum(tied.to(tl.int32), axis=0) > need:
            tied = tied & (idx <= _radix_smallest(idx, tied, need))
        sel = sel | tied
        dst = tl.cumsum(sel.to(tl.int32), axis=0) - 1
        tl.store(out_row + dst, idx, mask=sel)


@triton.jit
def _select_row_kernel(
    logits_ptr,
    stride,
    lens_ptr,
    total_ptr,
    out_ptr,
    out_stride,
    width,
    K: tl.constexpr,
    DENSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exact top-K over a whole row whose candidate list missed."""
    row = tl.program_id(0)
    length = _row_length(lens_ptr, row, width)
    total = tl.load(total_ptr + row)
    if (length <= K) | ((total >= K) & (total <= DENSE)):
        return
    row_ptr = logits_ptr + row.to(tl.int64) * stride
    out_row = out_ptr + row.to(tl.int64) * out_stride
    offs = tl.arange(0, BLOCK)
    bins = tl.arange(0, 256)
    t = tl.full((), 0, tl.uint32)
    rem = K
    for r in tl.static_range(4):
        shift = 24 - 8 * r
        h = tl.zeros((256,), tl.int32)
        for base in range(0, length, BLOCK):
            pos = base + offs
            m = pos < length
            keys = _ordered_key(tl.load(row_ptr + pos, mask=m, other=0.0))
            if r > 0:
                m = m & ((keys >> (shift + 8)) == (t >> (shift + 8)))
            h += tl.histogram(((keys >> shift) & 255).to(tl.int32), 256, mask=m)
        at_or_above = tl.sum(h, axis=0) - tl.cumsum(h, axis=0) + h
        b = tl.max(tl.where(at_or_above >= rem, bins, -1), axis=0)
        rem -= tl.sum(tl.where(bins > b, h, 0), axis=0)
        t = t | (b.to(tl.uint32) << shift)
    # rem positions tied at t are still needed; the lowest ones win.
    tied_total = 0
    for base in range(0, length, BLOCK):
        pos = base + offs
        m = pos < length
        keys = _ordered_key(tl.load(row_ptr + pos, mask=m, other=0.0))
        tied_total += tl.sum((m & (keys == t)).to(tl.int32), axis=0)
    last_tied = length
    if tied_total > rem:
        v = tl.full((), 0, tl.int32)
        for r in tl.static_range(4):
            shift = 24 - 8 * r
            h = tl.zeros((256,), tl.int32)
            for base in range(0, length, BLOCK):
                pos = base + offs
                m = pos < length
                keys = _ordered_key(tl.load(row_ptr + pos, mask=m, other=0.0))
                m = m & (keys == t)
                if r > 0:
                    m = m & ((pos >> (shift + 8)) == (v >> (shift + 8)))
                h += tl.histogram((pos >> shift) & 255, 256, mask=m)
            at_or_below = tl.cumsum(h, axis=0)
            b = tl.min(tl.where(at_or_below >= rem, bins, 256), axis=0)
            rem -= tl.sum(tl.where(bins < b, h, 0), axis=0)
            v = v | (b << shift)
        last_tied = v
    written = 0
    for base in range(0, length, BLOCK):
        pos = base + offs
        m = pos < length
        keys = _ordered_key(tl.load(row_ptr + pos, mask=m, other=0.0))
        sel = m & ((keys > t) | ((keys == t) & (pos <= last_tied)))
        dst = written + tl.cumsum(sel.to(tl.int32), axis=0) - 1
        tl.store(out_row + dst, pos, mask=sel)
        written += tl.sum(sel.to(tl.int32), axis=0)


def _filter_programs(num_rows: int) -> int:
    programs = triton.next_power_of_2(triton.cdiv(_FILTER_TARGET_PROGRAMS, num_rows))
    return min(64, max(4, programs))


def fast_topk_workspace_shapes(
    num_rows: int,
) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
    """(cutoff, total, staged keys, staged positions, dense keys, dense
    positions) for num_rows rows."""
    return (
        ((num_rows,), torch.int32),
        ((num_rows,), torch.int32),
        ((num_rows, _STAGING), torch.int32),
        ((num_rows, _STAGING), torch.int32),
        ((num_rows, FAST_TOPK_DENSE), torch.int32),
        ((num_rows, FAST_TOPK_DENSE), torch.int32),
    )


def fast_topk(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    topk_indices: torch.Tensor,
    topk: int,
    workspace: list[torch.Tensor] | None = None,
) -> None:
    """Row `r` selects the top `topk` of `logits[r, :row_ends[r]]` into
    `topk_indices[r]` (int32 positions, unordered, -1 past a short row)."""
    assert logits.dtype == torch.float32 and logits.stride(1) == 1
    assert topk_indices.dtype == torch.int32 and topk_indices.stride(1) == 1
    assert row_ends.dtype == torch.int32 and row_ends.is_contiguous()
    assert topk & (topk - 1) == 0 and 2 * topk <= FAST_TOPK_TARGET
    num_rows, width = logits.shape
    if num_rows == 0:
        return
    if workspace is None:
        workspace = [
            torch.empty(shape, dtype=dtype, device=logits.device)
            for shape, dtype in fast_topk_workspace_shapes(num_rows)
        ]
    cutoff, total, staged_key, staged_idx, dense_key, dense_idx = workspace
    programs = _filter_programs(num_rows)
    stride = logits.stride(0)
    _cutoff_kernel[(num_rows,)](
        logits,
        stride,
        row_ends,
        cutoff,
        total,
        width,
        TARGET=FAST_TOPK_TARGET,
        DENSE=FAST_TOPK_DENSE,
        SAMPLES=FAST_TOPK_SAMPLES,
        SEGMENT=_CUTOFF_SEGMENT,
        num_warps=_CUTOFF_WARPS,
    )
    _filter_kernel[(num_rows, programs)](
        logits,
        stride,
        row_ends,
        cutoff,
        total,
        staged_key,
        staged_idx,
        dense_key,
        dense_idx,
        width,
        K=topk,
        PROGRAMS=programs,
        STAGING=_STAGING,
        DENSE=FAST_TOPK_DENSE,
        SEGMENT=_SEGMENT,
        SEGMENTS_PER_TILE=_SEGMENTS_PER_TILE,
        COPY_BLOCK=_COPY_BLOCK,
        num_warps=_FILTER_WARPS,
    )
    _select_kernel[(num_rows,)](
        row_ends,
        total,
        dense_key,
        dense_idx,
        topk_indices,
        topk_indices.stride(0),
        width,
        K=topk,
        DENSE=FAST_TOPK_DENSE,
        num_warps=_SELECT_WARPS,
    )
    _select_row_kernel[(num_rows,)](
        logits,
        stride,
        row_ends,
        total,
        topk_indices,
        topk_indices.stride(0),
        width,
        K=topk,
        DENSE=FAST_TOPK_DENSE,
        BLOCK=_ROW_BLOCK,
        num_warps=_ROW_WARPS,
    )
