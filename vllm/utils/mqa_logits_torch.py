# SPDX-License-Identifier: Apache-2.0
"""sm_80 patch: the DSA indexer's MQA logits without DeepGEMM.

DeepGEMM has MQA-logits kernels for SM90, SM100 and SM120 only, so on an older
CUDA part (an A100) `vllm.utils.deep_gemm` sends the FP8 indexer here: both
prefill (`fp8_mqa_logits`, flat gathered K with per-row `[ks, ke)` windows) and
decode (`fp8_paged_mqa_logits`, paged K cache, static CUDA-graph-capturable
launch grid with zero host reads and runtime `lanes`) run as fused Triton
kernels using FP16 Tensor Cores with FP32 accumulation.

    logits[i, j] = sum_h weights[i, h] * relu(q[i, h, :] . k[j, :] * k_scale[j])

Arithmetic notes:
- Q and K are FP8 (e4m3fn) values, K has one non-negative (`k_scale >= 0`) fp32
  scale per token and Q's scale is already folded into `weights` (as on SM90).
  Because `k_scale >= 0`, ReLU commutes with `k_scale` and `k_scale` is applied
  after the head-weighted sum.
- Triton has no `fp8e4nv` type below sm_89. Each finite e4m3fn byte (all 254
  non-NaN codes: normals, subnormals, and +-0) maps bit-exact to FP16 * 2^-8
  via `((x & 0x80) << 8) | ((x & 0x7F) << 7)`; sm_80 FP16 Tensor Cores preserve
  the resulting FP16 subnormals with 0.0 error across all 254 x 254 byte pairs,
  and the 2^8 factor for K is folded into `weights` once per CTA.
- The two e4m3fn NaN byte encodings (`0x7F`, `0xFF`) decode to finite +-480.0
  rather than NaN; the engine's quantizers clamp to +-448.0 and never emit them.

Like DeepGEMM's, the columns past a row's last K position are not cleaned.
"""

import os

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# Kept for compatibility with tests/configs that referenced the old torch path.
_SCRATCH_ELEMS = int(os.environ.get("VLLM_TORCH_MQA_LOGITS_SCRATCH_ELEMS", 64 << 20))

# Prefill kernel tuning knobs (env-overridable).
_PREFILL_BLOCK_M = int(os.environ.get("VLLM_TRITON_MQA_PREFILL_BM", 32))
_PREFILL_BLOCK_N = int(os.environ.get("VLLM_TRITON_MQA_PREFILL_BN", 128))
_PREFILL_WARPS = int(os.environ.get("VLLM_TRITON_MQA_PREFILL_WARPS", 4))
_PREFILL_STAGES = int(os.environ.get("VLLM_TRITON_MQA_PREFILL_STAGES", 1))
_PREFILL_TARGET_CTAS = int(os.environ.get("VLLM_TRITON_MQA_PREFILL_CTAS", 432))

# Decode kernel tuning knobs (env-overridable).
_PAGED_TARGET_CTAS = int(os.environ.get("VLLM_TRITON_MQA_LOGITS_CTAS", 648))
_PAGED_WARPS = int(os.environ.get("VLLM_TRITON_MQA_LOGITS_WARPS", 4))
_PAGED_STAGES = int(os.environ.get("VLLM_TRITON_MQA_LOGITS_STAGES", 2))
_PAGED_GROUP_M = int(os.environ.get("VLLM_TRITON_MQA_LOGITS_GROUP_M", 4))


def use_torch_mqa_logits() -> bool:
    return current_platform.is_cuda() and not current_platform.has_device_capability(
        90
    )


@triton.jit
def _e4m3_to_f16_div256(byte):
    """Exact FP8 e4m3fn -> FP16 * 2^-8 for all 254 finite byte values (normals,
    subnormals, +-0). Decodes NaN encodings 0x7F/0xFF to +-1.875 (+-480 after *256).

    For e4m3fn [S:1][E4:4 (bias 7)][M3:3], placing S at bit 15 and [E4][M3] at
    bits [13:7] of IEEE binary16 [S:1][E5:5 (bias 15)][M10:10] yields:
      - normals (E4>=1): (-1)^S * (1 + M3/8) * 2^(E4 - 15) = val * 2^-8
      - subnormals (E4==0): (-1)^S * (M3*2^7 / 2^10) * 2^-14 = val * 2^-8
      - zeros: +-0.0
    """
    x = byte.to(tl.uint16)
    bits = ((x & 0x80) << 8) | ((x & 0x7F) << 7)
    return bits.to(tl.float16, bitcast=True)


@triton.jit
def _e4m3_to_f16(byte):
    """Exact FP8 e4m3fn -> FP16 for all 254 finite byte values."""
    return _e4m3_to_f16_div256(byte) * tl.full((), 256.0, tl.float16)


@triton.jit
def _prefill_score_k_tile(
    k_ptr,
    k_scale_ptr,
    k_stride_n,
    ks_scale_stride,
    q_base_m,
    q_off_dm,
    q_stride_h,
    w_cta,
    w_stride_m,
    w_stride_h,
    m_local,
    m_mask,
    dims,
    n_local,
    k_abs_start,
    k_rel,
    max_len_for_tile,
    num_keys,
    full_k,
    q0,
    q1,
    q2,
    q3,
    w0,
    w1,
    w2,
    w3,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_CONTIG: tl.constexpr,
    KS_CONTIG: tl.constexpr,
):
    k_tile_ptr = k_ptr + k_abs_start * (HEAD_DIM if K_CONTIG else k_stride_n)
    k_sc_tile_ptr = k_scale_ptr + k_abs_start * (1 if KS_CONTIG else ks_scale_stride)
    k_off = n_local[:, None] * (HEAD_DIM if K_CONTIG else k_stride_n) + dims[None, :]
    ks_off = n_local if KS_CONTIG else n_local * ks_scale_stride

    if full_k:
        k_u8 = tl.load(k_tile_ptr + k_off)
        k_sc = tl.load(k_sc_tile_ptr + ks_off).to(tl.float32)
    else:
        k_abs = k_abs_start + n_local.to(tl.int64)
        k_valid = (k_rel < max_len_for_tile) & (k_abs >= 0) & (k_abs < num_keys)
        k_u8 = tl.load(k_tile_ptr + k_off, mask=k_valid[:, None], other=0)
        k_sc = tl.load(k_sc_tile_ptr + ks_off, mask=k_valid, other=0.0).to(tl.float32)

    # K stays [BLOCK_N, HEAD_DIM] row-major as operand A (no per-tile K transpose).
    k_f16 = _e4m3_to_f16_div256(k_u8)

    if NUM_HEADS == 4:
        logits_nm = (
            tl.maximum(tl.dot(k_f16, q0, out_dtype=tl.float32), 0.0) * w0[None, :]
        )
        logits_nm += (
            tl.maximum(tl.dot(k_f16, q1, out_dtype=tl.float32), 0.0) * w1[None, :]
        )
        logits_nm += (
            tl.maximum(tl.dot(k_f16, q2, out_dtype=tl.float32), 0.0) * w2[None, :]
        )
        logits_nm += (
            tl.maximum(tl.dot(k_f16, q3, out_dtype=tl.float32), 0.0) * w3[None, :]
        )
    else:
        logits_nm = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for h in tl.static_range(NUM_HEADS):
            qh = tl.load(
                q_base_m + h * q_stride_h + q_off_dm, mask=m_mask[None, :], other=0.0
            )
            wh = (
                tl.load(
                    w_cta + m_local * w_stride_m + h * w_stride_h,
                    mask=m_mask,
                    other=0.0,
                ).to(tl.float32)
                * 256.0
            )
            logits_nm += (
                tl.maximum(tl.dot(k_f16, qh, out_dtype=tl.float32), 0.0) * wh[None, :]
            )
    return tl.trans(logits_nm * k_sc[:, None])


@triton.jit
def _prefill_mqa_logits_kernel(
    q_f16_ptr,  # [H, D, M] fp16 (M fastest -> no per-tile K or Q transpose)
    weights_ptr,
    k_ptr,
    k_scale_ptr,
    cu_ks_ptr,
    cu_ke_ptr,
    out_ptr,
    q_stride_h,
    q_stride_d,
    w_stride_m,
    w_stride_h,
    k_stride_n,
    ks_scale_stride,
    cu_ks_stride,
    cu_ke_stride,
    out_stride,
    num_rows,
    num_keys,
    max_seqlen_k,
    k_splits,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_CONTIG: tl.constexpr,
    KS_CONTIG: tl.constexpr,
    OUT_ALIGN4: tl.constexpr,
):
    # pid_m varies fastest so CTAs sharing a pid_k step through the same K tiles
    # concurrently and share K in L2.
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    m_start = pid_m * BLOCK_M
    m_local = tl.arange(0, BLOCK_M)
    m_offs = m_start + m_local
    m_mask = m_offs < num_rows
    full_m = (m_start + BLOCK_M) <= num_rows

    ks = tl.load(cu_ks_ptr + m_offs.to(tl.int64) * cu_ks_stride, mask=m_mask, other=0).to(
        tl.int32
    )
    ke = tl.load(cu_ke_ptr + m_offs.to(tl.int64) * cu_ke_stride, mask=m_mask, other=0).to(
        tl.int32
    )
    row_len = tl.where(m_mask, tl.minimum(tl.maximum(ke - ks, 0), max_seqlen_k), 0)
    max_len = tl.max(row_len, axis=0)
    num_k_tiles = tl.cdiv(max_len, BLOCK_N)
    if pid_k >= num_k_tiles:
        return

    dims = tl.max_contiguous(tl.multiple_of(tl.arange(0, HEAD_DIM), 16), HEAD_DIM)
    n_local = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_N), 16), BLOCK_N)

    # Scalar int64 CTA base pointers keep tile-relative offsets in int32 for v4 loads/stores.
    q_base_m = q_f16_ptr + m_start.to(tl.int64)
    q_off_dm = dims[:, None] * q_stride_d + m_local[None, :]
    w_cta = weights_ptr + m_start.to(tl.int64) * w_stride_m
    out_cta = out_ptr + m_start.to(tl.int64) * out_stride
    out_s = tl.multiple_of(out_stride, 4) if OUT_ALIGN4 else out_stride
    out_local_row = m_local[:, None] * out_s

    if NUM_HEADS == 4:
        q0 = tl.load(q_base_m + 0 * q_stride_h + q_off_dm, mask=m_mask[None, :], other=0.0)
        q1 = tl.load(q_base_m + 1 * q_stride_h + q_off_dm, mask=m_mask[None, :], other=0.0)
        q2 = tl.load(q_base_m + 2 * q_stride_h + q_off_dm, mask=m_mask[None, :], other=0.0)
        q3 = tl.load(q_base_m + 3 * q_stride_h + q_off_dm, mask=m_mask[None, :], other=0.0)
        w0 = (
            tl.load(w_cta + m_local * w_stride_m + 0 * w_stride_h, mask=m_mask, other=0.0).to(
                tl.float32
            )
            * 256.0
        )
        w1 = (
            tl.load(w_cta + m_local * w_stride_m + 1 * w_stride_h, mask=m_mask, other=0.0).to(
                tl.float32
            )
            * 256.0
        )
        w2 = (
            tl.load(w_cta + m_local * w_stride_m + 2 * w_stride_h, mask=m_mask, other=0.0).to(
                tl.float32
            )
            * 256.0
        )
        w3 = (
            tl.load(w_cta + m_local * w_stride_m + 3 * w_stride_h, mask=m_mask, other=0.0).to(
                tl.float32
            )
            * 256.0
        )
    else:
        q0 = 0
        q1 = 0
        q2 = 0
        q3 = 0
        w0 = 0
        w1 = 0
        w2 = 0
        w3 = 0

    has_work = m_mask & (row_len > 0)
    ks_min = tl.min(tl.where(has_work, ks, 0x7FFFFFFF), axis=0)
    ks_max = tl.max(tl.where(has_work, ks, -0x7FFFFFFF), axis=0)
    min_len = tl.min(tl.where(m_mask, row_len, 0x7FFFFFFF), axis=0)

    if ks_min == ks_max:
        base_ks = ks_min.to(tl.int64)
        for kt in range(pid_k, num_k_tiles, k_splits):
            k_start = kt * BLOCK_N
            k_rel = k_start + n_local
            k_abs_start = base_ks + k_start
            full_k = (
                (k_start + BLOCK_N <= min_len)
                & (k_abs_start + BLOCK_N <= num_keys)
                & (k_abs_start >= 0)
            )
            logits = _prefill_score_k_tile(
                k_ptr,
                k_scale_ptr,
                k_stride_n,
                ks_scale_stride,
                q_base_m,
                q_off_dm,
                q_stride_h,
                w_cta,
                w_stride_m,
                w_stride_h,
                m_local,
                m_mask,
                dims,
                n_local,
                k_abs_start,
                k_rel,
                max_len,
                num_keys,
                full_k,
                q0,
                q1,
                q2,
                q3,
                w0,
                w1,
                w2,
                w3,
                NUM_HEADS=NUM_HEADS,
                HEAD_DIM=HEAD_DIM,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                K_CONTIG=K_CONTIG,
                KS_CONTIG=KS_CONTIG,
            ).to(out_ptr.dtype.element_ty)

            out_tile_ptr = out_cta + k_start
            if full_k & full_m:
                tl.store(out_tile_ptr + out_local_row + n_local[None, :], logits)
            elif full_k:
                tl.store(
                    out_tile_ptr + out_local_row + n_local[None, :],
                    logits,
                    mask=m_mask[:, None],
                )
            else:
                store_mask = m_mask[:, None] & (k_rel[None, :] < row_len[:, None])
                tl.store(
                    out_tile_ptr + out_local_row + n_local[None, :],
                    logits,
                    mask=store_mask,
                )
    else:
        # Fallback for a block straddling request boundaries with different ks.
        # Rescores the BLOCK_M tile once per distinct ks in the block (cheap for
        # contiguous multi-request chunks; would be slow for per-row sliding windows).
        for kt in range(pid_k, num_k_tiles, k_splits):
            k_start = kt * BLOCK_N
            k_rel = k_start + n_local
            rem = m_mask & (row_len > k_start)
            while tl.max(rem.to(tl.int32), axis=0) > 0:
                cur_ks = tl.min(tl.where(rem, ks, 0x7FFFFFFF), axis=0)
                cur_rows = rem & (ks == cur_ks)
                cur_max_len = tl.max(tl.where(cur_rows, row_len, 0), axis=0)
                k_abs_start = cur_ks.to(tl.int64) + k_start
                logits = _prefill_score_k_tile(
                    k_ptr,
                    k_scale_ptr,
                    k_stride_n,
                    ks_scale_stride,
                    q_base_m,
                    q_off_dm,
                    q_stride_h,
                    w_cta,
                    w_stride_m,
                    w_stride_h,
                    m_local,
                    m_mask,
                    dims,
                    n_local,
                    k_abs_start,
                    k_rel,
                    cur_max_len,
                    num_keys,
                    False,
                    q0,
                    q1,
                    q2,
                    q3,
                    w0,
                    w1,
                    w2,
                    w3,
                    NUM_HEADS=NUM_HEADS,
                    HEAD_DIM=HEAD_DIM,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    K_CONTIG=K_CONTIG,
                    KS_CONTIG=KS_CONTIG,
                ).to(out_ptr.dtype.element_ty)
                store_mask = cur_rows[:, None] & (k_rel[None, :] < row_len[:, None])
                tl.store(
                    out_cta + k_start + out_local_row + n_local[None, :],
                    logits,
                    mask=store_mask,
                )
                rem = rem & (~cur_rows)


def fp8_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
    logits_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """`deep_gemm.fp8_fp4_mqa_logits` for FP8 Q and K with non-negative fp32 K
    scales: compressed logits [M, max_seqlen_k], row `i` holding K positions
    `[cu_seqlen_ks[i], cu_seqlen_ke[i])` from column zero."""
    q_values, q_scale = q
    k_values, k_scale = kv
    assert q_scale is None, "the sm_80 MQA logits take FP8 Q only"
    assert k_scale.dtype == torch.float32 and k_scale.ndim == 1
    num_rows, num_heads, head_dim = q_values.shape
    num_keys = k_values.shape[0]
    out = torch.empty(
        (num_rows, max_seqlen_k), dtype=logits_dtype, device=q_values.device
    )
    if num_rows == 0 or max_seqlen_k == 0 or num_keys == 0:
        return out

    # Pre-convert tiny Q [M, H, D] -> [H, D, M] fp16 once (<= 2 MiB at M=2048) so
    # K stays row-major [BLOCK_N, HEAD_DIM] into tl.dot with zero per-tile transpose.
    q_hdm = (
        q_values.view(torch.float8_e4m3fn)
        .to(torch.float16)
        .permute(1, 2, 0)
        .contiguous()
    )
    if k_values.stride(-1) != 1:
        k_values = k_values.contiguous()
    k_bytes = k_values.view(torch.uint8)

    if num_rows <= 16:
        block_m = 16
    else:
        block_m = _PREFILL_BLOCK_M
    block_n = _PREFILL_BLOCK_N

    num_m_tiles = triton.cdiv(num_rows, block_m)
    num_k_tiles = triton.cdiv(max_seqlen_k, block_n)
    k_splits = min(num_k_tiles, max(1, triton.cdiv(_PREFILL_TARGET_CTAS, num_m_tiles)))
    grid = (num_m_tiles, k_splits)

    k_contig = k_bytes.data_ptr() % 16 == 0 and k_bytes.stride(0) == head_dim
    ks_contig = k_scale.stride(0) == 1
    out_align4 = (
        out.data_ptr() % 16 == 0
        and out.stride(0) % max(4, 16 // out.element_size()) == 0
    )

    _prefill_mqa_logits_kernel[grid](
        q_hdm,
        weights,
        k_bytes,
        k_scale,
        cu_seqlen_ks,
        cu_seqlen_ke,
        out,
        q_hdm.stride(0),
        q_hdm.stride(1),
        weights.stride(0),
        weights.stride(1),
        k_bytes.stride(0),
        k_scale.stride(0),
        cu_seqlen_ks.stride(0),
        cu_seqlen_ke.stride(0),
        out.stride(0),
        num_rows,
        num_keys,
        max_seqlen_k,
        k_splits,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        K_CONTIG=k_contig,
        KS_CONTIG=ks_contig,
        OUT_ALIGN4=out_align4,
        num_warps=_PREFILL_WARPS,
        num_stages=_PREFILL_STAGES,
    )
    return out


@triton.jit
def _load_paged_k_and_scale(
    cache_ptr,
    cache_f32_ptr,
    phys_page,
    page_stride,
    page_stride_f32,
    slot,
    dims,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ALIGNED_SCALES: tl.constexpr,
    PAGE_ALIGN16: tl.constexpr,
):
    ps = tl.multiple_of(page_stride, 16) if PAGE_ALIGN16 else page_stride
    page_base = phys_page.to(tl.int64) * ps
    page_k_ptr = cache_ptr + page_base
    k_u8 = tl.load(page_k_ptr + slot[:, None] * HEAD_DIM + dims[None, :])
    k_f16 = _e4m3_to_f16_div256(k_u8)
    if ALIGNED_SCALES:
        ps_f32 = (
            tl.multiple_of(page_stride_f32, 4) if PAGE_ALIGN16 else page_stride_f32
        )
        scale_ptr_f32 = (
            cache_f32_ptr
            + phys_page.to(tl.int64) * ps_f32
            + (BLOCK_SIZE * HEAD_DIM) // 4
        )
        scale = tl.load(scale_ptr_f32 + slot)
    else:
        scale_base = page_k_ptr + BLOCK_SIZE * HEAD_DIM
        s4 = slot * 4
        b0 = tl.load(scale_base + s4).to(tl.int32)
        b1 = tl.load(scale_base + s4 + 1).to(tl.int32)
        b2 = tl.load(scale_base + s4 + 2).to(tl.int32)
        b3 = tl.load(scale_base + s4 + 3).to(tl.int32)
        scale = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).to(
            tl.float32, bitcast=True
        )
    return k_f16, scale


@triton.jit
def _paged_mqa_logits_grouped_kernel(
    q_ptr,
    weights_ptr,
    cache_ptr,
    cache_f32_ptr,
    context_lens_ptr,
    block_table_ptr,
    out_ptr,
    weights_stride,
    block_table_stride,
    block_table_width,
    out_stride,
    page_stride,
    page_stride_f32,
    num_rows,
    max_model_len,
    lanes,
    NEXT_N: tl.constexpr,
    CTX_PER_ROW: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_M: tl.constexpr,
    ALIGNED_SCALES: tl.constexpr,
    PAGE_ALIGN16: tl.constexpr,
    OUT_ALIGN4: tl.constexpr,
):
    # One program per (row_group, lane); `lanes` is a runtime arg so distinct
    # batch sizes share one compiled kernel. Groups GROUP_M consecutive rows so
    # MTP verify rows (flattened or native) sharing physical KV pages read each
    # page once and execute one [BLOCK_SIZE, HEAD_DIM] @ [HEAD_DIM, GROUP_M*H]
    # Tensor Core dot. Mixed-request groups fall back per-page in registers with
    # zero host reads, staying 100% CUDA-graph capturable.
    group_id = tl.program_id(0)
    lane = tl.program_id(1)

    r_base = group_id * GROUP_M
    r_local = tl.arange(0, GROUP_M)
    r_offs = r_base + r_local
    r_mask = r_offs < num_rows
    req_ids = r_offs // NEXT_N

    if CTX_PER_ROW:
        raw_ctx = tl.load(context_lens_ptr + r_offs, mask=r_mask, other=0).to(tl.int32)
    else:
        sub_ids = r_offs % NEXT_N
        req_ctx = tl.load(context_lens_ptr + req_ids, mask=r_mask, other=0).to(tl.int32)
        raw_ctx = req_ctx - NEXT_N + 1 + sub_ids
    ctx_vec = tl.where(
        r_mask, tl.minimum(tl.maximum(raw_ctx, 0), max_model_len), 0
    )
    max_ctx = tl.max(ctx_vec, axis=0)
    num_pages = tl.minimum(tl.cdiv(max_ctx, BLOCK_SIZE), block_table_width)
    if lane >= num_pages:
        return

    dims = tl.max_contiguous(tl.multiple_of(tl.arange(0, HEAD_DIM), 16), HEAD_DIM)
    slot = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_SIZE), 16), BLOCK_SIZE)
    col_offs = tl.arange(0, GROUP_M * NUM_HEADS)
    q_row_idx = r_base * NUM_HEADS + col_offs
    q_col_mask = q_row_idx < (num_rows * NUM_HEADS)
    q_cta = q_ptr + (r_base * NUM_HEADS).to(tl.int64) * HEAD_DIM
    q_u8 = tl.load(
        q_cta + col_offs[:, None] * HEAD_DIM + dims[None, :],
        mask=q_col_mask[:, None],
        other=0,
    )
    q_f16_t = tl.trans(_e4m3_to_f16(q_u8))

    w_r = r_base + (col_offs // NUM_HEADS)
    w_h = col_offs % NUM_HEADS
    w_all = (
        tl.load(
            weights_ptr + w_r.to(tl.int64) * weights_stride + w_h,
            mask=q_col_mask,
            other=0.0,
        ).to(tl.float32)
        * 256.0
    )

    bt_row_base = block_table_ptr + req_ids.to(tl.int64) * block_table_stride
    out_cta = out_ptr + r_base.to(tl.int64) * out_stride
    out_s = tl.multiple_of(out_stride, 4) if OUT_ALIGN4 else out_stride
    out_row_off = r_local[:, None] * out_s
    min_ctx = tl.min(tl.where(r_mask, ctx_vec, 0x7FFFFFFF), axis=0)

    for p in range(lane, num_pages, lanes):
        p_start = p * BLOCK_SIZE
        active = r_mask & (p_start < ctx_vec)
        pages = tl.load(bt_row_base + p, mask=active, other=-1).to(tl.int32)
        p_min = tl.min(tl.where(active, pages, 0x7FFFFFFF), axis=0)
        p_max = tl.max(tl.where(active, pages, -1), axis=0)
        full_page = (p_start + BLOCK_SIZE) <= min_ctx
        out_tile_ptr = out_cta + p_start

        if p_min == p_max:
            if p_min >= 0:
                k_f16, scale = _load_paged_k_and_scale(
                    cache_ptr,
                    cache_f32_ptr,
                    p_min,
                    page_stride,
                    page_stride_f32,
                    slot,
                    dims,
                    BLOCK_SIZE=BLOCK_SIZE,
                    HEAD_DIM=HEAD_DIM,
                    ALIGNED_SCALES=ALIGNED_SCALES,
                    PAGE_ALIGN16=PAGE_ALIGN16,
                )
                scores = (
                    tl.maximum(tl.dot(k_f16, q_f16_t, out_dtype=tl.float32), 0.0)
                    * w_all[None, :]
                )
                logits = (
                    tl.sum(tl.reshape(scores, (BLOCK_SIZE, GROUP_M, NUM_HEADS)), axis=2)
                    * scale[:, None]
                )
                out_vals = tl.trans(logits).to(out_ptr.dtype.element_ty)
                if full_page:
                    tl.store(
                        out_tile_ptr + out_row_off + slot[None, :],
                        out_vals,
                        mask=r_mask[:, None],
                    )
                else:
                    pos = p_start + slot
                    tl.store(
                        out_tile_ptr + out_row_off + slot[None, :],
                        out_vals,
                        mask=active[:, None] & (pos[None, :] < ctx_vec[:, None]),
                    )
        else:
            rem = active & (pages >= 0)
            while tl.max(rem.to(tl.int32), axis=0) > 0:
                cur_p = tl.min(tl.where(rem, pages, 0x7FFFFFFF), axis=0)
                cur_mask = rem & (pages == cur_p)
                k_f16, scale = _load_paged_k_and_scale(
                    cache_ptr,
                    cache_f32_ptr,
                    cur_p,
                    page_stride,
                    page_stride_f32,
                    slot,
                    dims,
                    BLOCK_SIZE=BLOCK_SIZE,
                    HEAD_DIM=HEAD_DIM,
                    ALIGNED_SCALES=ALIGNED_SCALES,
                    PAGE_ALIGN16=PAGE_ALIGN16,
                )
                scores = (
                    tl.maximum(tl.dot(k_f16, q_f16_t, out_dtype=tl.float32), 0.0)
                    * w_all[None, :]
                )
                logits = (
                    tl.sum(tl.reshape(scores, (BLOCK_SIZE, GROUP_M, NUM_HEADS)), axis=2)
                    * scale[:, None]
                )
                out_vals = tl.trans(logits).to(out_ptr.dtype.element_ty)
                if full_page:
                    tl.store(
                        out_tile_ptr + out_row_off + slot[None, :],
                        out_vals,
                        mask=cur_mask[:, None],
                    )
                else:
                    pos = p_start + slot
                    tl.store(
                        out_tile_ptr + out_row_off + slot[None, :],
                        out_vals,
                        mask=cur_mask[:, None] & (pos[None, :] < ctx_vec[:, None]),
                    )
                rem = rem & (~cur_mask)


@triton.jit
def _paged_mqa_logits_single_kernel(
    q_ptr,
    weights_ptr,
    cache_ptr,
    cache_f32_ptr,
    context_lens_ptr,
    block_table_ptr,
    out_ptr,
    weights_stride,
    block_table_stride,
    block_table_width,
    out_stride,
    page_stride,
    page_stride_f32,
    max_model_len,
    lanes,
    NEXT_N: tl.constexpr,
    CTX_PER_ROW: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ALIGNED_SCALES: tl.constexpr,
    PAGE_ALIGN16: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.program_id(1)
    req_id = row // NEXT_N

    if CTX_PER_ROW:
        raw_ctx = tl.load(context_lens_ptr + row).to(tl.int32)
    else:
        sub_id = row % NEXT_N
        raw_ctx = (
            tl.load(context_lens_ptr + req_id).to(tl.int32) - NEXT_N + 1 + sub_id
        )
    ctx_len = tl.minimum(tl.maximum(raw_ctx, 0), max_model_len)
    num_pages = tl.minimum(tl.cdiv(ctx_len, BLOCK_SIZE), block_table_width)
    if lane >= num_pages:
        return

    dims = tl.max_contiguous(tl.multiple_of(tl.arange(0, HEAD_DIM), 16), HEAD_DIM)
    slot = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_SIZE), 16), BLOCK_SIZE)
    heads = tl.arange(0, NUM_HEADS)
    row_64 = row.to(tl.int64)

    q_cta = q_ptr + row_64 * (NUM_HEADS * HEAD_DIM)
    q_u8 = tl.load(q_cta + heads[:, None] * HEAD_DIM + dims[None, :])
    q_f16_t = tl.trans(_e4m3_to_f16(q_u8))
    weights = (
        tl.load(weights_ptr + row_64 * weights_stride + heads).to(tl.float32) * 256.0
    )

    bt_base = block_table_ptr + req_id.to(tl.int64) * block_table_stride
    out_base = out_ptr + row_64 * out_stride

    for p in range(lane, num_pages, lanes):
        phys_page = tl.load(bt_base + p).to(tl.int32)
        if phys_page >= 0:
            k_f16, scale = _load_paged_k_and_scale(
                cache_ptr,
                cache_f32_ptr,
                phys_page,
                page_stride,
                page_stride_f32,
                slot,
                dims,
                BLOCK_SIZE=BLOCK_SIZE,
                HEAD_DIM=HEAD_DIM,
                ALIGNED_SCALES=ALIGNED_SCALES,
                PAGE_ALIGN16=PAGE_ALIGN16,
            )
            scores = tl.maximum(tl.dot(k_f16, q_f16_t, out_dtype=tl.float32), 0.0)
            logits = (tl.sum(scores * weights[None, :], axis=1) * scale).to(
                out_ptr.dtype.element_ty
            )
            p_start = p * BLOCK_SIZE
            if p_start + BLOCK_SIZE <= ctx_len:
                tl.store(out_base + p_start + slot, logits)
            else:
                tl.store(
                    out_base + p_start + slot,
                    logits,
                    mask=(p_start + slot) < ctx_len,
                )


def fp8_paged_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    logits_dtype: torch.dtype = torch.float32,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """`deep_gemm.fp8_fp4_paged_mqa_logits` for FP8 Q and a paged FP8 K cache
    [num_blocks, block_size, 1, D + 4] (per block: the tokens' D value bytes,
    then their non-negative fp32 scales): logits [B * next_n, max_model_len],
    each row over its request's K positions from column zero.

    `context_lens` is one length per row ([B, next_n] or flattened), or [B]
    with the rows of a request ending `next_n - 1, ..., 0` positions early.
    Shapes and the launch grid depend on nothing read from the device.
    """
    q_values, q_scale = q
    assert q_scale is None, "the sm_80 MQA logits take FP8 Q only"
    assert indices is None, "the varlen form is SM100's"
    batch, next_n, num_heads, head_dim = q_values.shape
    num_rows = batch * next_n
    out = torch.empty(
        (num_rows, max_model_len), dtype=logits_dtype, device=q_values.device
    )
    if num_rows == 0 or max_model_len == 0:
        return out

    assert kv_cache.ndim == 4 and kv_cache.dtype == torch.uint8
    assert kv_cache.shape[-1] == head_dim + 4 and kv_cache.stride(-1) == 1
    block_size = kv_cache.shape[1]
    assert kv_cache.stride(1) == head_dim + 4
    assert block_size >= 16 and (block_size & (block_size - 1)) == 0
    assert block_tables.stride(-1) == 1

    ctx_per_row = context_lens.numel() == num_rows
    if not ctx_per_row:
        assert context_lens.numel() == batch
    ctx_1d = context_lens.reshape(-1)
    if not ctx_1d.is_contiguous():
        ctx_1d = ctx_1d.contiguous()

    q_bytes = q_values.contiguous().view(torch.uint8)
    weights_2d = weights.reshape(-1, num_heads)[:num_rows]
    assert weights_2d.stride(-1) == 1

    page_stride = kv_cache.stride(0)
    aligned_scales = (
        kv_cache.data_ptr() % 4 == 0
        and page_stride % 4 == 0
        and (block_size * head_dim) % 4 == 0
        and kv_cache.shape[-1] % 4 == 0
    )
    page_align16 = kv_cache.data_ptr() % 16 == 0 and page_stride % 16 == 0
    if aligned_scales:
        cache_f32 = kv_cache.view(torch.float32)
        page_stride_f32 = page_stride // 4
    else:
        cache_f32 = kv_cache
        page_stride_f32 = 0

    out_align4 = (
        out.data_ptr() % 16 == 0
        and out.stride(0) % max(4, 16 // out.element_size()) == 0
    )
    max_pages = triton.cdiv(max_model_len, block_size)
    use_grouped = _PAGED_GROUP_M > 1 and num_rows >= 2 and num_heads == 4

    if use_grouped:
        group_m = _PAGED_GROUP_M
        num_groups = triton.cdiv(num_rows, group_m)
        lanes = min(max_pages, max(1, triton.cdiv(_PAGED_TARGET_CTAS, num_groups)))
        grid = (num_groups, lanes)
        _paged_mqa_logits_grouped_kernel[grid](
            q_bytes,
            weights_2d,
            kv_cache,
            cache_f32,
            ctx_1d,
            block_tables,
            out,
            weights_2d.stride(0),
            block_tables.stride(0),
            block_tables.shape[1],
            out.stride(0),
            page_stride,
            page_stride_f32,
            num_rows,
            max_model_len,
            lanes,
            NEXT_N=next_n,
            CTX_PER_ROW=ctx_per_row,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            BLOCK_SIZE=block_size,
            GROUP_M=group_m,
            ALIGNED_SCALES=aligned_scales,
            PAGE_ALIGN16=page_align16,
            OUT_ALIGN4=out_align4,
            num_warps=_PAGED_WARPS,
            num_stages=_PAGED_STAGES,
        )
    else:
        lanes = min(max_pages, max(1, triton.cdiv(_PAGED_TARGET_CTAS, num_rows)))
        grid = (num_rows, lanes)
        _paged_mqa_logits_single_kernel[grid](
            q_bytes,
            weights_2d,
            kv_cache,
            cache_f32,
            ctx_1d,
            block_tables,
            out,
            weights_2d.stride(0),
            block_tables.stride(0),
            block_tables.shape[1],
            out.stride(0),
            page_stride,
            page_stride_f32,
            max_model_len,
            lanes,
            NEXT_N=next_n,
            CTX_PER_ROW=ctx_per_row,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            BLOCK_SIZE=block_size,
            ALIGNED_SCALES=aligned_scales,
            PAGE_ALIGN16=page_align16,
            num_warps=_PAGED_WARPS,
            num_stages=_PAGED_STAGES,
        )
    return out
