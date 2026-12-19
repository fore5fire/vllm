"""Standalone GPU correctness test for sm_80 software FP8 emulation across:
  Item #1: indexer.py (_ml5_indexer_q_quant_scale, _fused_indexer_k_norm_cache_kernel)
  Item #4: sparse_mqa_fp8_cache.py (write_fp8_rows)
           sparse_mqa_triton.py (triton_sparse_mqa_fp8_fwd [final + split],
                                 triton_sparse_mqa_fp8_gather_bf16)
Also verifies CUDA graph capture + replay and bit-exactness over all 254 finite
FP8 e4m3fn bytes. Peak GPU allocation < 40 MiB.
"""

import math
import torch

from vllm.models.mistral.mistral_large5.nvidia import (
    indexer,
    sparse_mqa_fp8_cache as fp8_cache,
    sparse_mqa_triton as mqa_triton,
)

d = torch.device("cuda")
torch.manual_seed(0)
assert fp8_cache._use_sw_fp8_e4m3(), "Expected sm_80 software FP8 path on this GPU"

ok = True


def ref_ue8m0_scale(amax: torch.Tensor, amax_floor: float, fp8_max: float = 448.0):
    amax = torch.maximum(amax.float(), torch.tensor(amax_floor, dtype=torch.float32, device=amax.device))
    scale = amax / fp8_max
    bits = (scale.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    scale = bits.view(torch.float32)
    qscale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    return scale, qscale


# ==============================================================================
# 1a. Item #1: _ml5_indexer_q_quant_scale (Q quant + weight scale + topk clear)
# ==============================================================================
for num_tokens, n_heads_pad in [(1, 4), (17, 4), (64, 32)]:
    q = (torch.randn(num_tokens, 4, 128, dtype=torch.bfloat16, device=d) * 15.0)
    q[0, 0].zero_()  # exercise amax_floor
    if num_tokens > 1:
        q[1, 2] = 1e-4  # tiny subnormals
        q[1, 3] = 5000.0  # saturation
    w = torch.randn(num_tokens, 4, dtype=torch.bfloat16, device=d)
    topk_buf = torch.full((num_tokens + 8, 2048), 99, dtype=torch.int32, device=d)
    ws = 128**-0.5 * 4**-0.5
    amax_floor = 1e-10

    q_fp8, w_out = indexer._ml5_indexer_q_quant_scale(
        q, w, n_heads_pad, ws, amax_floor, topk_buf
    )

    # Exact PyTorch reference
    qf = q.float()
    sc, qsc = ref_ue8m0_scale(qf.abs().amax(dim=-1), amax_floor)
    ref_q = torch.zeros((num_tokens, n_heads_pad, 128), dtype=torch.uint8, device=d)
    ref_q[:, :4, :] = torch.clamp(qf * qsc.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    ref_w = torch.zeros((num_tokens, n_heads_pad), dtype=torch.float32, device=d)
    ref_w[:, :4] = w.float() * sc * ws

    q_exact = torch.equal(q_fp8.view(torch.uint8), ref_q)
    w_err = (w_out - ref_w).abs().max().item()
    topk_cleared = bool((topk_buf[:num_tokens] == -1).all().item())
    topk_untouched = bool((topk_buf[num_tokens:] == 99).all().item())
    print(
        f"[#1 Q quant] T={num_tokens:2d} Hpad={n_heads_pad:2d}: "
        f"q_byte_exact={q_exact} w_err={w_err:.2e} topk_clr={topk_cleared} tail_ok={topk_untouched}"
    )
    ok &= q_exact and w_err < 1e-5 and topk_cleared and topk_untouched

# CUDA graph capture check for Q quant
s_q = torch.randn(8, 4, 128, dtype=torch.bfloat16, device=d) * 10.0
s_w = torch.randn(8, 4, dtype=torch.bfloat16, device=d)
s_tb = torch.zeros(8, 2048, dtype=torch.int32, device=d)
indexer._ml5_indexer_q_quant_scale(s_q, s_w, 4, ws, 1e-10, s_tb)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    g_q, g_w = indexer._ml5_indexer_q_quant_scale(s_q, s_w, 4, ws, 1e-10, s_tb)
new_q = torch.randn(8, 4, 128, dtype=torch.bfloat16, device=d) * 20.0
new_w = torch.randn(8, 4, dtype=torch.bfloat16, device=d)
s_q.copy_(new_q); s_w.copy_(new_w); s_tb.fill_(7)
g.replay(); torch.cuda.synchronize()
eq_q, eq_w = indexer._ml5_indexer_q_quant_scale(new_q, new_w, 4, ws, 1e-10, torch.zeros_like(s_tb))
g_ok = torch.equal(g_q.view(torch.uint8), eq_q.view(torch.uint8)) and torch.equal(g_w, eq_w) and bool((s_tb == -1).all())
print(f"[#1 Q quant] CUDA graph replay == eager: {g_ok}")
ok &= g_ok

# ==============================================================================
# 1b. Item #1: _fused_indexer_k_norm_cache_kernel (LayerNorm + FP8 quant + cache)
# ==============================================================================
T, BS, NBLK = 37, 64, 8
index_k = torch.randn(T, 128, dtype=torch.bfloat16, device=d) * 5.0
index_k[3].zero_()  # zero row -> amax_floor
ln_w = torch.randn(128, dtype=torch.bfloat16, device=d)
ln_b = torch.randn(128, dtype=torch.bfloat16, device=d)
eps = 1e-6
slots = torch.randperm(NBLK * BS, dtype=torch.int64, device=d)[:T]
slots[-5:] = -1  # padded slots must not write!
cache = torch.full((NBLK, BS, 132), 0x5A, dtype=torch.uint8, device=d)
cache_f32 = cache.view(torch.float32)

indexer._fused_indexer_k_norm_cache_kernel[(T,)](
    index_k, index_k.stride(0), ln_w, ln_b, eps, slots, T,
    cache, cache_f32, BS, cache.stride(0), 1e-10,
    INDEX_K_DIM=128, INDEX_K_BLOCK_SIZE=128, INDEXER_CACHE_MX_SCALE=False,
    FP8_MAX=448.0, USE_FNUZ=False, SW_FP8=True, num_warps=1,
)

# Reference
kf = index_k.float()
mean = kf.mean(dim=-1, keepdim=True)
var = ((kf - mean) ** 2).mean(dim=-1, keepdim=True)
normed = ((kf - mean) * torch.rsqrt(var + eps) * ln_w.float() + ln_b.float()).to(torch.bfloat16).float()
ksc, kqsc = ref_ue8m0_scale(normed.abs().amax(dim=-1), 1e-10)
ref_k_u8 = torch.clamp(normed * kqsc.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)

max_byte_diff = 0
scale_exact = True
for t in range(T):
    sl = slots[t].item()
    if sl < 0:
        continue
    b, o = sl // BS, sl % BS
    flat_blk = cache[b].reshape(-1)
    got_vals = flat_blk[o * 128 : (o + 1) * 128]
    got_sc = flat_blk[BS * 128 + o * 4 : BS * 128 + (o + 1) * 4].view(torch.float32).item()
    # Allow 1-ULP in bf16 LayerNorm rsqrt/mean rounding, verify quantized values match closely
    got_deq = got_vals.view(torch.float8_e4m3fn).float() * got_sc
    ref_deq = ref_k_u8[t].view(torch.float8_e4m3fn).float() * ksc[t].item()
    if not torch.equal(got_vals, ref_k_u8[t]):
        rel = ((got_deq - ref_deq).abs() / (ref_deq.abs().mean() + 1e-6)).max().item()
        max_byte_diff = max(max_byte_diff, rel)
    scale_exact &= (got_sc == ksc[t].item())
print(f"[#1 K norm+quant+cache] scale_exact={scale_exact} max_deq_diff={max_byte_diff:.2e}")
ok &= scale_exact and max_byte_diff < 5e-2

# ==============================================================================
# 2a. Item #4: sparse_mqa_fp8_cache.write_fp8_rows (528-byte rows)
# ==============================================================================
T4, BS4, NBLK4 = 40, 64, 6
key4 = torch.randn(T4, 256, dtype=torch.bfloat16, device=d) * 8.0
val4 = torch.randn(T4, 256, dtype=torch.bfloat16, device=d) * 8.0
key4[0].zero_(); val4[0].zero_()
slots4 = torch.randperm(NBLK4 * BS4, dtype=torch.int64, device=d)[:T4]
slots4[-3:] = -1
kv_cache4 = torch.zeros((NBLK4, BS4, 528), dtype=torch.uint8, device=d)

fp8_cache.write_fp8_rows(key4, val4, kv_cache4, slots4, scale_floor=1e-4)

w_byte_exact = True
w_scale_exact = True
for t in range(T4):
    sl = slots4[t].item()
    if sl < 0:
        continue
    row = kv_cache4[sl // BS4, sl % BS4]
    got_scales = row[512:].view(torch.float32)
    for part, src in enumerate((key4[t].float(), val4[t].float())):
        for grp in range(2):
            x = src[grp * 128 : (grp + 1) * 128]
            sc, qsc = ref_ue8m0_scale(x.abs().amax(), 448.0 * 1e-4)
            ref_u8 = torch.clamp(x * qsc, -448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
            got_u8 = row[part * 256 + grp * 128 : part * 256 + (grp + 1) * 128]
            w_byte_exact &= torch.equal(got_u8, ref_u8)
            w_scale_exact &= (got_scales[part * 2 + grp].item() == sc.item())
print(f"[#4 write_fp8_rows] byte_exact={w_byte_exact} scale_exact={w_scale_exact}")
ok &= w_byte_exact and w_scale_exact

# ==============================================================================
# 2b. Item #4: triton_sparse_mqa_fp8_gather_bf16 (all 254 finite bytes + OOB)
# ==============================================================================
all_b = torch.arange(256, dtype=torch.uint8, device=d)
all_b = torch.where((all_b & 0x7F) == 0x7F, torch.zeros_like(all_b), all_b)
kv_all = torch.zeros((4, 1, 528), dtype=torch.uint8, device=d)
for r in range(4):
    kv_all[r, 0, :256] = all_b.roll(r * 17)
    kv_all[r, 0, 256:512] = all_b.roll(r * 31 + 5)
    scs = torch.pow(2.0, torch.tensor([-8 + r, -2 + r, 0, 3 - r], dtype=torch.float32, device=d))
    kv_all[r, 0, 512:] = scs.view(torch.uint8)
sel = torch.tensor([2, -1, 0, 3, 99, 1], dtype=torch.int32, device=d)
deq = mqa_triton.triton_sparse_mqa_fp8_gather_bf16(kv_all, sel)

gather_exact = True
for i, r in enumerate(sel.tolist()):
    if r < 0 or r >= 4:
        gather_exact &= bool((deq[i] == 0).all().item())
    else:
        scs = kv_all[r, 0, 512:].view(torch.float32)
        ref_row = torch.empty(512, dtype=torch.bfloat16, device=d)
        for g_idx in range(4):
            u = kv_all[r, 0, g_idx * 128 : (g_idx + 1) * 128].view(torch.float8_e4m3fn).float()
            ref_row[g_idx * 128 : (g_idx + 1) * 128] = (u * scs[g_idx]).to(torch.bfloat16)
        gather_exact &= torch.equal(deq[i, 0], ref_row)
print(f"[#4 gather_bf16 all 254 bytes + OOB] bit_exact={gather_exact}")
ok &= gather_exact

# ==============================================================================
# 2c. Item #4: triton_sparse_mqa_fp8_fwd (final + split, H=32 & 64, CUDA graph)
# ==============================================================================
S_KV = 512
k_raw = torch.randn(S_KV, 256, dtype=torch.bfloat16, device=d) * 2.0
v_raw = torch.randn(S_KV, 256, dtype=torch.bfloat16, device=d) * 2.0
kv_fp8_cache = torch.zeros((1, S_KV, 528), dtype=torch.uint8, device=d)
fp8_cache.write_fp8_rows(k_raw, v_raw, kv_fp8_cache, torch.arange(S_KV, dtype=torch.int64, device=d), scale_floor=1e-4)
kv_fp8_flat = kv_fp8_cache.view(S_KV, 1, 528)
kv_bf16_deq = mqa_triton.triton_sparse_mqa_fp8_gather_bf16(kv_fp8_flat, torch.arange(S_KV, dtype=torch.int32, device=d))
sm_scale = 256**-0.5

for h_q, num_splits in [(16, 1), (32, 1), (32, 4), (64, 1), (64, 4)]:
    s_q = 4
    q_t = torch.randn(s_q, h_q, 256, dtype=torch.bfloat16, device=d)
    idx_t = torch.randint(0, S_KV, (s_q, 1, 128), dtype=torch.int32, device=d)
    idx_t[0, 0, 80:] = -1
    topk_len = torch.tensor([80, 128, 17, 0], dtype=torch.int32, device=d)

    out_fp8, max_fp8, lse_fp8 = mqa_triton.triton_sparse_mqa_fp8_fwd(
        q_t, kv_fp8_flat, idx_t, sm_scale, topk_length=topk_len, num_splits=num_splits
    )
    out_bf16, max_bf16, lse_bf16 = mqa_triton.triton_sparse_mqa_fwd(
        q_t, kv_bf16_deq, idx_t, sm_scale, topk_length=topk_len, num_splits=num_splits
    )
    out_diff = (out_fp8.float() - out_bf16.float()).abs().max().item()
    # Compare finite entries of lse
    fin = torch.isfinite(lse_bf16)
    lse_diff = (lse_fp8[fin] - lse_bf16[fin]).abs().max().item() if fin.any() else 0.0
    zero_row_ok = bool((out_fp8[3] == 0).all().item())
    print(
        f"[#4 sparse_mqa_fp8_fwd] H={h_q:2d} splits={num_splits}: "
        f"out_max_diff_vs_bf16={out_diff:.2e} lse_diff={lse_diff:.2e} empty_row_zero={zero_row_ok}"
    )
    ok &= out_diff < 2e-2 and lse_diff < 2e-2 and zero_row_ok

# CUDA graph capture + replay for triton_sparse_mqa_fp8_fwd
q_g = torch.randn(4, 32, 256, dtype=torch.bfloat16, device=d)
idx_g = torch.randint(0, S_KV, (4, 1, 128), dtype=torch.int32, device=d)
tl_g = torch.tensor([128, 64, 32, 100], dtype=torch.int32, device=d)
mqa_triton.triton_sparse_mqa_fp8_fwd(q_g, kv_fp8_flat, idx_g, sm_scale, topk_length=tl_g, num_splits=4)
cg = torch.cuda.CUDAGraph()
with torch.cuda.graph(cg):
    go, gm, gl = mqa_triton.triton_sparse_mqa_fp8_fwd(
        q_g, kv_fp8_flat, idx_g, sm_scale, topk_length=tl_g, num_splits=4
    )
q_g2 = torch.randn_like(q_g)
q_g.copy_(q_g2)
cg.replay(); torch.cuda.synchronize()
eo, em, el = mqa_triton.triton_sparse_mqa_fp8_fwd(
    q_g2, kv_fp8_flat, idx_g, sm_scale, topk_length=tl_g, num_splits=4
)
cg_ok = torch.equal(go, eo) and torch.equal(gl, el)
print(f"[#4 sparse_mqa_fp8_fwd] CUDA graph replay == eager: {cg_ok}")
ok &= cg_ok

# Quick H=16, topk=2048 BF16 vs FP8 decode timing (Mistral 5 Nano geometry)
S_BENCH = 4096
k_b = torch.randn(S_BENCH, 256, dtype=torch.bfloat16, device=d)
v_b = torch.randn(S_BENCH, 256, dtype=torch.bfloat16, device=d)
kv_fp8_b = torch.zeros((1, S_BENCH, 528), dtype=torch.uint8, device=d)
fp8_cache.write_fp8_rows(k_b, v_b, kv_fp8_b, torch.arange(S_BENCH, dtype=torch.int64, device=d), scale_floor=1e-4)
kv_fp8_bf = kv_fp8_b.view(S_BENCH, 1, 528)
kv_bf16_bf = mqa_triton.triton_sparse_mqa_fp8_gather_bf16(kv_fp8_bf, torch.arange(S_BENCH, dtype=torch.int32, device=d))
for sq in (4, 32):
    qb = torch.randn(sq, 16, 256, dtype=torch.bfloat16, device=d)
    ib = torch.randint(0, S_BENCH, (sq, 1, 2048), dtype=torch.int32, device=d)
    tlb = torch.full((sq,), 2048, dtype=torch.int32, device=d)
    outb = torch.empty_like(qb)
    def _time(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(8):
                fn()
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(50):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / 50.0
    t_bf = _time(lambda: mqa_triton.triton_sparse_mqa_fwd(qb, kv_bf16_bf, ib, sm_scale, topk_length=tlb, out=outb))
    t_fp = _time(lambda: mqa_triton.triton_sparse_mqa_fp8_fwd(qb, kv_fp8_bf, ib, sm_scale, topk_length=tlb, out=outb))
    print(f"[#4 timing H=16 topk=2048 T={sq:2d} x8 layers] BF16={t_bf:.3f} ms ({t_bf/8*1000:.1f} us/L) | FP8_sm80={t_fp:.3f} ms ({t_fp/8*1000:.1f} us/L)")

print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated() / (1024**2):.1f} MiB")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
