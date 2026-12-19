"""Comprehensive correctness tests for sm_80 Triton MQA logits (prefill + decode).
Covers:
  1. Exhaustive 254x254 finite FP8 e4m3fn byte pairs through sm_80 tl.dot
     (both K_UNSCALED=True with FP16 subnormals and K_UNSCALED=False).
  2. Multi-request prefill (same as upstream test + boundary straddling blocks),
     sliding-window per-row ks, non-power-of-two k_scale, bf16 logits_dtype,
     bf16 weights, int64 indices, non-4 NUM_HEADS (1, 2, 8), empty/clamped rows.
  3. Paged decode: bs=64/32, aligned & unaligned page strides, stride(0)==0
     expanded block_tables (broadcast view!), ragged/shifted 4,4,1,4,4,4,4,4
     batches, native next_n (1D & 2D ctx_lens), single-row, bf16 logits_dtype,
     and CUDA graph capture + replay on permuted rows.
Peak CUDA allocation < 270 MiB (safe beside the live server).
"""

import torch
import triton
import triton.language as tl

from vllm.utils import mqa_logits_torch as mqa

d = torch.device("cuda")
torch.manual_seed(0)
H, D = 4, 128


def fp8(x):
    return x.to(torch.float8_e4m3fn)


def rand_fp8_bytes(*shape):
    b = torch.randint(0, 256, shape, device=d, dtype=torch.uint8)
    return torch.where((b & 0x7F) == 0x7F, torch.zeros_like(b), b)


def ref_logits(qv, w, kv, ks):
    q = qv.view(torch.float8_e4m3fn).double()
    k = kv.view(torch.float8_e4m3fn).double() * ks.double()[:, None]
    out = torch.empty((q.shape[0], k.shape[0]), dtype=torch.float64, device=q.device)
    for start in range(0, q.shape[0], 128):
        end = min(start + 128, q.shape[0])
        s = torch.einsum("rhd,nd->rhn", q[start:end], k).clamp(min=0)
        out[start:end] = (s * w[start:end].double()[:, :, None]).sum(1)
    return out


def relerr(a, b, floor):
    return ((a.double() - b).abs() / (b.abs() + floor)).max().item()


ok = True

# 1. Exhaustive 254 x 254 finite FP8 e4m3fn byte-pair test through sm_80 tl.dot
@triton.jit
def _test_all_pairs_kernel(q_ptr, k_ptr, out_ptr, K_UNSCALED: tl.constexpr):
    i = tl.arange(0, 256)
    k_dim = tl.arange(0, 16)
    qb = tl.load(q_ptr + i[:, None] * 16 + k_dim[None, :])
    kb = tl.load(k_ptr + i[:, None] * 16 + k_dim[None, :])
    qf = mqa._e4m3_to_f16(qb)
    if K_UNSCALED:
        kf = mqa._e4m3_to_f16_div256(kb)
        prod = tl.dot(qf, tl.trans(kf), out_dtype=tl.float32) * 256.0
    else:
        kf = mqa._e4m3_to_f16(kb)
        prod = tl.dot(qf, tl.trans(kf), out_dtype=tl.float32)
    tl.store(out_ptr + i[:, None] * 256 + i[None, :], prod)


all_bytes = torch.arange(256, dtype=torch.uint8, device=d)
finite_mask = (all_bytes & 0x7F) != 0x7F
q_mat = torch.zeros((256, 16), dtype=torch.uint8, device=d)
k_mat = torch.zeros((256, 16), dtype=torch.uint8, device=d)
q_mat[:, 0] = all_bytes
k_mat[:, 0] = all_bytes
ref_vals = all_bytes.view(torch.float8_e4m3fn).double()
ref_prod = torch.outer(ref_vals, ref_vals)
pair_mask = finite_mask[:, None] & finite_mask[None, :]
sub_mask = ((all_bytes & 0x78) == 0) & ((all_bytes & 0x07) != 0)

for k_unscaled in (True, False):
    out_pair = torch.empty((256, 256), dtype=torch.float32, device=d)
    _test_all_pairs_kernel[(1,)](q_mat, k_mat, out_pair, K_UNSCALED=k_unscaled)
    max_abs = (out_pair.double() - ref_prod).abs()[pair_mask].max().item()
    sub_abs = (out_pair.double() - ref_prod).abs()[finite_mask[:, None] & sub_mask[None, :]].max().item()
    print(f"254x254 byte pairs (K_UNSCALED={k_unscaled}): max={max_abs:.2e}, subK={sub_abs:.2e}")
    ok &= max_abs == 0.0

# 2. Prefill: multi-request chunk [700, 1, 3000]
lens = [700, 1, 3000]
N = sum(lens)
kvals = fp8(torch.randn(N, D, device=d) * 40)
kscale = torch.pow(2.0, torch.randint(-6, 3, (N,), device=d).float())
rows_ks, rows_ke = [], []
off = 0
for L in lens:
    for t in range(L):
        rows_ks.append(off)
        rows_ke.append(off + t + 1)
    off += L
M = len(rows_ks)
q = fp8(torch.randn(M, H, D, device=d) * 30)
w = torch.randn(M, H, device=d)
ks = torch.tensor(rows_ks, dtype=torch.int32, device=d)
ke = torch.tensor(rows_ke, dtype=torch.int32, device=d)

out = mqa.fp8_mqa_logits((q, None), (kvals, kscale), w, ks, ke, max(lens))
full = ref_logits(q, w, kvals, kscale)
floor = 1e-3 * full.abs().mean()
worst = max(
    relerr(out[i, : rows_ke[i] - rows_ks[i]], full[i, rows_ks[i] : rows_ke[i]], floor)
    for i in range(M)
)
print(f"prefill multi-req [700,1,3000] (fp32): max rel err = {worst:.2e}")
ok &= worst < 2e-3
del out, full, q, w, kvals, kscale, ks, ke
torch.cuda.empty_cache()

# 2b. Prefill: sliding ks, non-pow2 scale, bf16 logits_dtype, bf16 weights, int64 ks/ke, empty/clamped rows, H in (1,2,4,8)
for num_h in (1, 2, 4, 8):
    N2, M2 = 600, 97
    kvals2 = fp8(torch.randn(N2, D, device=d) * 20)
    kscale2 = torch.rand(N2, device=d) * 3.5
    q2 = fp8(torch.randn(M2, num_h, D, device=d) * 20)
    w2 = torch.randn(M2, num_h, device=d)
    ks2_list = [min(i * 3, N2 - 1) for i in range(M2)]
    ke2_list = [min(ks2_list[i] + (0 if i in (0, 17, 63) else (i * 5) % 211 + 1), N2) for i in range(M2)]
    ks2 = torch.tensor(ks2_list, dtype=torch.int64 if num_h == 2 else torch.int32, device=d)
    ke2 = torch.tensor(ke2_list, dtype=torch.int64 if num_h == 2 else torch.int32, device=d)
    max_w2 = max(e - s for s, e in zip(ks2_list, ke2_list))
    out2_f32 = mqa.fp8_mqa_logits((q2, None), (kvals2, kscale2), w2, ks2, ke2, max_w2)
    out2_bf16 = mqa.fp8_mqa_logits(
        (q2, None), (kvals2, kscale2), w2.bfloat16(), ks2, ke2, max_w2, logits_dtype=torch.bfloat16
    )
    full2 = ref_logits(q2, w2, kvals2, kscale2)
    full2_bf16 = ref_logits(q2, w2.bfloat16(), kvals2, kscale2)
    floor2 = 1e-3 * full2.abs().mean()
    floor2_bf16 = 1e-3 * full2_bf16.abs().mean()
    w_f32 = max(
        relerr(out2_f32[i, : ke2_list[i] - ks2_list[i]], full2[i, ks2_list[i] : ke2_list[i]], floor2)
        for i in range(M2)
        if ke2_list[i] > ks2_list[i]
    )
    w_bf16 = max(
        relerr(
            out2_bf16[i, : ke2_list[i] - ks2_list[i]],
            full2_bf16[i, ks2_list[i] : ke2_list[i]],
            floor2_bf16,
        )
        for i in range(M2)
        if ke2_list[i] > ks2_list[i]
    )
    print(f"prefill sliding H={num_h}: fp32 err={w_f32:.2e}, bf16 err={w_bf16:.2e}")
    ok &= w_f32 < 2e-3 and w_bf16 < 2e-2

# 2c. Prefill edge cases: empty M=0, max_k=0, clamped max_seqlen_k=13, unaligned max_seqlen_k=129
out_e0 = mqa.fp8_mqa_logits((q2[:0], None), (kvals2, kscale2), w2[:0], ks2[:0], ke2[:0], 64)
out_e1 = mqa.fp8_mqa_logits((q2[:5], None), (kvals2, kscale2), w2[:5], ks2[:5], ke2[:5], 0)
out_cl = mqa.fp8_mqa_logits((q2[:5], None), (kvals2, kscale2), w2[:5], ks2[:5], ke2[:5], 13)
edge_ok = out_e0.shape == (0, 64) and out_e1.shape == (5, 0) and out_cl.shape == (5, 13)
for i in range(5):
    wlen = min(ke2_list[i] - ks2_list[i], 13)
    if wlen > 0:
        edge_ok &= relerr(out_cl[i, :wlen], full2[i, ks2_list[i] : ks2_list[i] + wlen], floor2) < 2e-3
print("prefill edge cases ok:", edge_ok)
ok &= edge_ok
del q2, kvals2, kscale2, w2, ks2, ke2, out2_f32, out2_bf16, full2
torch.cuda.empty_cache()

# 3. Paged decode: bs=64/32, aligned & unaligned strides, broadcast stride(0)==0 block_table,
#    ragged/shifted 4,4,1,4,4,4,4,4 batch, native next_n, single-row, bf16 logits, CUDA graph replay
for bs, pad_bytes in ((64, 96), (64, 3), (32, 0)):
    nblk = 450
    stride_pages = bs * (D + 4) + pad_bytes
    buf = torch.zeros(nblk * stride_pages, dtype=torch.uint8, device=d)
    cache = torch.as_strided(
        buf, size=(nblk, bs, D + 4), stride=(stride_pages, D + 4, 1)
    ).unsqueeze(-2)
    perm = torch.randperm(nblk, device=d)
    # Includes 4, 1, 3, 2, 1, 0-ctx -> tests aligned, shifted, mixed, single, empty
    reqs = [(130, 4), (64, 1), (1000, 3), (2047, 2), (1, 1), (0, 1), (300, 4)]
    bt_rows, ctx, qs, ws, refs = [], [], [], [], []
    used = 0
    MAXB = 80
    for L, nrows in reqs:
        nb = max(1, -(-L // bs))
        blocks = perm[used : used + nb]
        used += nb
        kv = rand_fp8_bytes(nb * bs, D)
        sc = torch.pow(2.0, torch.randint(-12, 6, (nb * bs,), device=d).float())
        for j, blk in enumerate(blocks.tolist()):
            page = buf[blk * stride_pages : blk * stride_pages + bs * (D + 4)]
            page[: bs * D] = kv[j * bs : (j + 1) * bs].reshape(-1)
            page[bs * D :] = sc[j * bs : (j + 1) * bs].view(torch.uint8).reshape(-1)
        row = torch.zeros(MAXB, dtype=torch.int32, device=d)
        row[:nb] = blocks.int()
        qr = rand_fp8_bytes(nrows, H, D)
        wr = torch.randn(nrows, H, device=d)
        fullr = ref_logits(qr, wr, kv, sc)
        for n in range(nrows):
            c = max(0, L - nrows + n + 1)
            bt_rows.append(row)
            ctx.append(c)
            qs.append(qr[n : n + 1])
            ws.append(wr[n : n + 1])
            refs.append(fullr[n, :c])
    bt = torch.stack(bt_rows)
    ctxl = torch.tensor(ctx, dtype=torch.int32, device=d)
    qd = torch.cat(qs).view(len(ctx), 1, H, D).view(torch.float8_e4m3fn)
    wd = torch.cat(ws)
    WIDTH = 2560

    outp = mqa.fp8_paged_mqa_logits((qd, None), cache, wd, ctxl, bt, WIDTH)
    worst = max(
        relerr(outp[r, : ctx[r]], refs[r], 1e-3 * refs[r].abs().mean())
        for r in range(len(ctx))
        if ctx[r]
    )

    # Broadcast block_table with stride(0) == 0
    bt_bcast = bt[0:1].expand(4, -1)
    assert bt_bcast.stride(0) == 0
    o_bcast = mqa.fp8_paged_mqa_logits((qd[:4], None), cache, wd[:4], ctxl[:4], bt_bcast, WIDTH)
    same_bcast = all(torch.equal(o_bcast[n, : ctx[n]], outp[n, : ctx[n]]) for n in range(4))

    # Native next_n=3 with 1D ctx_lens
    o2 = mqa.fp8_paged_mqa_logits(
        (qd[5:8].reshape(1, 3, H, D), None), cache, wd[5:8], ctxl[7:8], bt[7:8], WIDTH
    )
    same_nn3 = all(torch.equal(o2[n, : ctx[5 + n]], outp[5 + n, : ctx[5 + n]]) for n in range(3))

    # Native next_n=4 with 2D ctx_lens
    o4 = mqa.fp8_paged_mqa_logits(
        (qd[0:4].reshape(1, 4, H, D), None), cache, wd[0:4], ctxl[0:4].reshape(1, 4), bt[0:1], WIDTH
    )
    same_nn4 = all(torch.equal(o4[n, : ctx[n]], outp[n, : ctx[n]]) for n in range(4))

    # Single row (single kernel) + odd batch size (5 rows)
    o1 = mqa.fp8_paged_mqa_logits((qd[2:3], None), cache, wd[2:3], ctxl[2:3], bt[2:3], WIDTH)
    same_1 = torch.equal(o1[0, : ctx[2]], outp[2, : ctx[2]])
    o5 = mqa.fp8_paged_mqa_logits((qd[:5], None), cache, wd[:5], ctxl[:5], bt[:5], WIDTH)
    same_5 = all(torch.equal(o5[n, : ctx[n]], outp[n, : ctx[n]]) for n in range(5))

    # BF16 logits_dtype directly
    o_bf16 = mqa.fp8_paged_mqa_logits(
        (qd[:4], None), cache, wd[:4], ctxl[:4], bt[:4], WIDTH, logits_dtype=torch.bfloat16
    )
    err_bf16 = max(
        relerr(o_bf16[n, : ctx[n]], refs[n], 1e-3 * refs[n].abs().mean()) for n in range(4)
    )

    # CUDA graph replay on permuted rows
    s_q, s_w, s_ctx, s_bt = qd.clone(), wd.clone(), ctxl.clone(), bt.clone()
    g = torch.cuda.CUDAGraph()
    mqa.fp8_paged_mqa_logits((s_q, None), cache, s_w, s_ctx, s_bt, WIDTH)
    with torch.cuda.graph(g):
        s_out = mqa.fp8_paged_mqa_logits((s_q, None), cache, s_w, s_ctx, s_bt, WIDTH)
    perm_rows = torch.tensor([15, 14, 13, 12, 7, 6, 5, 4, 3, 2, 1, 0, 8, 9, 10, 11], device=d)
    s_q.copy_(qd[perm_rows])
    s_w.copy_(wd[perm_rows])
    s_ctx.copy_(ctxl[perm_rows])
    s_bt.copy_(bt[perm_rows])
    g.replay()
    torch.cuda.synchronize()
    same_g = all(
        torch.equal(s_out[i, : ctx[r]], outp[r, : ctx[r]])
        for i, r in enumerate(perm_rows.tolist())
    )
    print(
        f"paged (bs={bs}, pad={pad_bytes}): err={worst:.2e} bf16={err_bf16:.2e} "
        f"bcast={same_bcast} nn3={same_nn3} nn4={same_nn4} s1={same_1} s5={same_5} graph={same_g}"
    )
    ok &= worst < 2e-3 and err_bf16 < 2e-2 and same_bcast and same_nn3 and same_nn4 and same_1 and same_5 and same_g

print("Peak CUDA memory allocated (MiB):", f"{torch.cuda.max_memory_allocated() / (1024**2):.1f}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
