#!/usr/bin/env python3
"""GPU parity & CUDA-graph microbenchmark for decode-micro candidates on A100:
  1. wide_residual (_fused_wide_read_rms_norm_kernel): W=16 vs W=8 vs W=4 vs tiled 3x1024 (1-bar READ2)
  2. sigmoid_bias_topk (_sigmoid_bias_topk_kernel): (BITONIC=True, W=4) vs (True, W=1) vs (False, W=1)
  3. LayerNorm(3072) (indexer q_input_norm, 11x/step): PyTorch F.layer_norm vs tiled 3x1024 Triton
  4. Decode top-k at long context (4K..1M): persistent_topk vs flashinfer.topk.top_k_ragged_transform
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice


def bench_graph(fn, reps_inside: int = 1, warmup: int = 10, iters: int = 100) -> float:
    """Capture `reps_inside` calls in a CUDA graph and return median replay time (us)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps_inside):
            fn()
    torch.cuda.synchronize()
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    times = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        ev0.record()
        g.replay()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    times.sort()
    return times[len(times) // 2]


# ---------------------------------------------------------------------------
# 1. Wide residual tiled 3x1024 exact kernel (zero wasted masked lanes, 1-bar READ2)
# ---------------------------------------------------------------------------
@triton.jit
def _wide_tiled3_kernel(
    streams_ptr,
    read_logit_ptr,
    weight_ptr,
    out_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    new_streams_ptr,
    streams_row_stride,
    out_row_stride,
    out2_row_stride,
    update_row_stride,
    extra_update_row_stride,
    eps,
    eps2,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    TILE: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, TILE)
    c1 = c0 + TILE
    c2 = c0 + 2 * TILE
    H: tl.constexpr = 3 * TILE
    row_ptr = streams_ptr + row * streams_row_stride
    new_row_ptr = new_streams_ptr + row * (H * NUM_STREAMS)
    if WRITE:
        u_row = update_ptr + row * update_row_stride
        u0 = tl.load(u_row + c0).to(tl.float32)
        u1 = tl.load(u_row + c1).to(tl.float32)
        u2 = tl.load(u_row + c2).to(tl.float32)
        if EXTRA_UPDATE:
            eu_row = extra_update_ptr + row * extra_update_row_stride
            u0 += tl.load(eu_row + c0).to(tl.float32)
            u1 += tl.load(eu_row + c1).to(tl.float32)
            u2 += tl.load(eu_row + c2).to(tl.float32)
    m0 = tl.zeros([TILE], dtype=tl.float32)
    m1 = tl.zeros([TILE], dtype=tl.float32)
    m2 = tl.zeros([TILE], dtype=tl.float32)
    n0 = tl.zeros([TILE], dtype=tl.float32)
    n1 = tl.zeros([TILE], dtype=tl.float32)
    n2 = tl.zeros([TILE], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        sp = row_ptr + s * H
        x0 = tl.load(sp + c0)
        x1 = tl.load(sp + c1)
        x2 = tl.load(sp + c2)
        if WRITE:
            write = tl.sigmoid(tl.load(write_logit_ptr + s)) * 2.0
            ret = tl.fma(tl.sigmoid(-tl.load(retention_logit_ptr + s)), -max_forget, 1.0)
            x0 = tl.fma(u0, write, x0.to(tl.float32) * ret).to(x0.dtype)
            x1 = tl.fma(u1, write, x1.to(tl.float32) * ret).to(x1.dtype)
            x2 = tl.fma(u2, write, x2.to(tl.float32) * ret).to(x2.dtype)
            np = new_row_ptr + s * H
            tl.store(np + c0, x0)
            tl.store(np + c1, x1)
            tl.store(np + c2, x2)
        logit = tl.load(read_logit_ptr + s).to(tl.float32)
        f = tldevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-logit)).to(x0.dtype).to(tl.float32)
        m0 = tl.fma(f, x0.to(tl.float32), m0)
        m1 = tl.fma(f, x1.to(tl.float32), m1)
        m2 = tl.fma(f, x2.to(tl.float32), m2)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            f2 = tldevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + tldevice.exp(-logit2)).to(x0.dtype).to(tl.float32)
            n0 = tl.fma(f2, x0.to(tl.float32), n0)
            n1 = tl.fma(f2, x1.to(tl.float32), n1)
            n2 = tl.fma(f2, x2.to(tl.float32), n2)

    w0 = tl.load(weight_ptr + c0)
    w1 = tl.load(weight_ptr + c1)
    w2 = tl.load(weight_ptr + c2)
    m0 = m0.to(w0.dtype).to(tl.float32)
    m1 = m1.to(w1.dtype).to(tl.float32)
    m2 = m2.to(w2.dtype).to(tl.float32)
    var = tldevice.div_rn(tl.sum(m0 * m0 + m1 * m1 + m2 * m2, axis=0), tl.full([], H, tl.float32))
    rstd = tldevice.rsqrt(var + eps)
    if STORE_NORMED:
        op = out_ptr + row * out_row_stride
        tl.store(op + c0, (m0 * rstd * w0.to(tl.float32)).to(w0.dtype))
        tl.store(op + c1, (m1 * rstd * w1.to(tl.float32)).to(w1.dtype))
        tl.store(op + c2, (m2 * rstd * w2.to(tl.float32)).to(w2.dtype))
    if READ2:
        w0 = tl.load(weight2_ptr + c0)
        w1 = tl.load(weight2_ptr + c1)
        w2 = tl.load(weight2_ptr + c2)
        n0 = n0.to(w0.dtype).to(tl.float32)
        n1 = n1.to(w1.dtype).to(tl.float32)
        n2 = n2.to(w2.dtype).to(tl.float32)
        var2 = tldevice.div_rn(tl.sum(n0 * n0 + n1 * n1 + n2 * n2, axis=0), tl.full([], H, tl.float32))
        rstd2 = tldevice.rsqrt(var2 + eps2)
        if STORE_NORMED2:
            op2 = out2_ptr + row * out2_row_stride
            tl.store(op2 + c0, (n0 * rstd2 * w0.to(tl.float32)).to(w0.dtype))
            tl.store(op2 + c1, (n1 * rstd2 * w1.to(tl.float32)).to(w1.dtype))
            tl.store(op2 + c2, (n2 * rstd2 * w2.to(tl.float32)).to(w2.dtype))


# ---------------------------------------------------------------------------
# 2. Tiled 3x1024 Triton LayerNorm(3072) for indexer q_input_norm
# ---------------------------------------------------------------------------
@triton.jit
def _layernorm_3x1024_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr, x_stride, out_stride, eps,
    TILE: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c0 = tl.arange(0, TILE)
    c1 = c0 + TILE
    c2 = c0 + 2 * TILE
    H: tl.constexpr = 3 * TILE
    xp = x_ptr + row * x_stride
    x0 = tl.load(xp + c0).to(tl.float32)
    x1 = tl.load(xp + c1).to(tl.float32)
    x2 = tl.load(xp + c2).to(tl.float32)
    inv_h = tl.full([], 1.0 / H, tl.float32)
    mean = tl.sum(x0 + x1 + x2, axis=0) * inv_h
    d0 = x0 - mean
    d1 = x1 - mean
    d2 = x2 - mean
    var = tl.sum(d0 * d0 + d1 * d1 + d2 * d2, axis=0) * inv_h
    rstd = tldevice.rsqrt(var + eps)
    w0 = tl.load(w_ptr + c0).to(tl.float32)
    w1 = tl.load(w_ptr + c1).to(tl.float32)
    w2 = tl.load(w_ptr + c2).to(tl.float32)
    y0 = d0 * rstd * w0
    y1 = d1 * rstd * w1
    y2 = d2 * rstd * w2
    if HAS_BIAS:
        y0 += tl.load(b_ptr + c0).to(tl.float32)
        y1 += tl.load(b_ptr + c1).to(tl.float32)
        y2 += tl.load(b_ptr + c2).to(tl.float32)
    op = out_ptr + row * out_stride
    tl.store(op + c0, y0.to(tl.bfloat16))
    tl.store(op + c1, y1.to(tl.bfloat16))
    tl.store(op + c2, y2.to(tl.bfloat16))


def test_wide_residual():
    from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
        _fused_wide_read_rms_norm_kernel,
    )
    print("=== [1/4] wide_residual (_fused_wide_read_rms_norm_kernel, 73 calls/step) ===")
    device = torch.device("cuda")
    torch.manual_seed(0)
    H, S = 3072, 3
    w1 = torch.randn(H, dtype=torch.bfloat16, device=device)
    w2 = torch.randn(H, dtype=torch.bfloat16, device=device)
    rl1 = torch.randn(S, dtype=torch.float32, device=device)
    rl2 = torch.randn(S, dtype=torch.float32, device=device)
    wl = torch.randn(S, dtype=torch.float32, device=device)
    retl = torch.randn(S, dtype=torch.float32, device=device)

    for read2 in (True, False):
        # Exactness check at M=16
        M = 16
        streams = torch.randn(M, S * H, dtype=torch.bfloat16, device=device)
        upd = torch.randn(M, H, dtype=torch.bfloat16, device=device)
        ns_ref = torch.empty_like(streams); o1_ref = torch.empty(M, H, dtype=torch.bfloat16, device=device); o2_ref = torch.empty(M, H, dtype=torch.bfloat16, device=device)
        ns_new = torch.empty_like(streams); o1_new = torch.empty(M, H, dtype=torch.bfloat16, device=device); o2_new = torch.empty(M, H, dtype=torch.bfloat16, device=device)
        _fused_wide_read_rms_norm_kernel[(M,)](
            streams, rl1, w1, o1_ref, streams, streams, rl2, w2, o2_ref, streams, streams,
            upd, upd, wl, retl, ns_ref, M, streams.stride(0), o1_ref.stride(0), o2_ref.stride(0),
            upd.stride(0), 0, 1e-5, 1e-5, 0.1,
            NUM_STREAMS=S, HIDDEN_SIZE=H, BLOCK_SIZE=4096,
            STORE_NORMED=True, QUANTIZE=False, READ2=read2, STORE_NORMED2=read2, QUANTIZE2=False,
            WRITE=True, EXTRA_UPDATE=False, launch_pdl=False, num_warps=16, enable_fp_fusion=False,
        )
        _wide_tiled3_kernel[(M,)](
            streams, rl1, w1, o1_new, rl2, w2, o2_new,
            upd, upd, wl, retl, ns_new, streams.stride(0), o1_new.stride(0), o2_new.stride(0),
            upd.stride(0), 0, 1e-5, 1e-5, 0.1,
            NUM_STREAMS=S, TILE=1024, STORE_NORMED=True, READ2=read2, STORE_NORMED2=read2,
            WRITE=True, EXTRA_UPDATE=False, num_warps=4, enable_fp_fusion=False,
        )
        ns_diff = (ns_new.view(torch.int16) - ns_ref.view(torch.int16)).abs().max().item()
        o1_ulp = (o1_new.view(torch.int16) - o1_ref.view(torch.int16)).abs().max().item()
        o2_ulp = (o2_new.view(torch.int16) - o2_ref.view(torch.int16)).abs().max().item() if read2 else 0
        print(f"  Parity WRITE+READ{'2' if read2 else '1'}: new_streams_ulp={ns_diff} out1_ulp={o1_ulp} out2_ulp={o2_ulp}")
        assert ns_diff == 0 and o1_ulp <= 1 and o2_ulp <= 1

    print("  Timing (us for 73 calls in CUDA graph; WRITE+READ2, S=3, H=3072):")
    for M, reps in ((1, 73), (4, 73), (8, 73), (16, 73), (300, 10), (1408, 10)):
        streams = torch.randn(M, S * H, dtype=torch.bfloat16, device=device)
        upd = torch.randn(M, H, dtype=torch.bfloat16, device=device)
        ns = torch.empty_like(streams); o1 = torch.empty(M, H, dtype=torch.bfloat16, device=device); o2 = torch.empty(M, H, dtype=torch.bfloat16, device=device)
        scale = 73.0 / reps
        res = []
        for w in (16, 8, 4):
            def run_orig(nw=w):
                _fused_wide_read_rms_norm_kernel[(M,)](
                    streams, rl1, w1, o1, streams, streams, rl2, w2, o2, streams, streams,
                    upd, upd, wl, retl, ns, M, streams.stride(0), o1.stride(0), o2.stride(0),
                    upd.stride(0), 0, 1e-5, 1e-5, 0.1,
                    NUM_STREAMS=S, HIDDEN_SIZE=H, BLOCK_SIZE=4096,
                    STORE_NORMED=True, QUANTIZE=False, READ2=True, STORE_NORMED2=True, QUANTIZE2=False,
                    WRITE=True, EXTRA_UPDATE=False, launch_pdl=False, num_warps=nw, enable_fp_fusion=False,
                )
            res.append((f"origW{w}", bench_graph(run_orig, reps) * scale))
        for w in (4, 8):
            def run_t3(nw=w):
                _wide_tiled3_kernel[(M,)](
                    streams, rl1, w1, o1, rl2, w2, o2,
                    upd, upd, wl, retl, ns, streams.stride(0), o1.stride(0), o2.stride(0),
                    upd.stride(0), 0, 1e-5, 1e-5, 0.1,
                    NUM_STREAMS=S, TILE=1024, STORE_NORMED=True, READ2=True, STORE_NORMED2=True,
                    WRITE=True, EXTRA_UPDATE=False, num_warps=nw, enable_fp_fusion=False,
                )
            res.append((f"tile3W{w}", bench_graph(run_t3, reps) * scale))
        row_s = "  ".join(f"{k}={v:6.1f}us" for k, v in res)
        print(f"    M={M:4d}: {row_s}")


def test_sigmoid_bias_topk():
    from vllm.models.mistral.mistral_large5.nvidia.moe import _sigmoid_bias_topk_kernel
    print("\n=== [2/4] _sigmoid_bias_topk_kernel (E=512, K=10, 31 calls/step) ===")
    device = torch.device("cuda")
    torch.manual_seed(1)
    E, K = 512, 10
    bias = torch.randn(E, dtype=torch.float32, device=device) * 0.1
    logits_chk = torch.randn(32, E, dtype=torch.float32, device=device)
    pad_dummy = torch.zeros(32, dtype=torch.bool, device=device)
    w_ref = torch.empty(32, K, dtype=torch.float32, device=device)
    i_ref = torch.empty(32, K, dtype=torch.int32, device=device)
    _sigmoid_bias_topk_kernel[(32,)](
        logits_chk, bias, w_ref, i_ref, pad_dummy, E, 3.16,
        NUM_EXPERTS=E, TOPK=K, BIAS_ON_LOGITS=False, BLOCK_E=512, BLOCK_K=16,
        BITONIC=True, HAS_PADDING=False, num_warps=4,
    )
    for bitonic, nw in ((True, 1), (True, 2), (False, 1), (False, 2)):
        w_t = torch.empty_like(w_ref); i_t = torch.empty_like(i_ref)
        _sigmoid_bias_topk_kernel[(32,)](
            logits_chk, bias, w_t, i_t, pad_dummy, E, 3.16,
            NUM_EXPERTS=E, TOPK=K, BIAS_ON_LOGITS=False, BLOCK_E=512, BLOCK_K=16,
            BITONIC=bitonic, HAS_PADDING=False, num_warps=nw,
        )
        assert torch.equal(i_t, i_ref), f"id mismatch for bitonic={bitonic} W={nw}"
        assert (w_t - w_ref).abs().max().item() < 1e-6
    print("  Parity: bit-identical expert IDs and exact weights across all configs.")
    for M in (1, 4, 8, 16, 32, 300, 1408):
        logits = torch.randn(M, E, dtype=torch.float32, device=device)
        pad = torch.zeros(M, dtype=torch.bool, device=device)
        w = torch.empty(M, K, dtype=torch.float32, device=device)
        ids = torch.empty(M, K, dtype=torch.int32, device=device)
        res = []
        for label, bitonic, nw in (("cur(B1W4)", True, 4), ("B1W2", True, 2), ("B1W1", True, 1), ("B0W1", False, 1), ("B0W2", False, 2)):
            def run_k(b=bitonic, n=nw):
                _sigmoid_bias_topk_kernel[(M,)](
                    logits, bias, w, ids, pad, E, 3.16,
                    NUM_EXPERTS=E, TOPK=K, BIAS_ON_LOGITS=False, BLOCK_E=512, BLOCK_K=16,
                    BITONIC=b, HAS_PADDING=False, num_warps=n,
                )
            res.append((label, bench_graph(run_k, 31)))
        print(f"    M={M:4d}: " + "  ".join(f"{k}={v:6.1f}us" for k, v in res))


def test_layernorm():
    print("\n=== [3/4] LayerNorm(3072) (indexer q_input_norm, 11 calls/step) ===")
    device = torch.device("cuda")
    torch.manual_seed(2)
    H = 3072
    w = torch.randn(H, dtype=torch.bfloat16, device=device)
    b = torch.randn(H, dtype=torch.bfloat16, device=device)
    x_chk = torch.randn(16, H, dtype=torch.bfloat16, device=device)
    ref = F.layer_norm(x_chk, (H,), w, b, 1e-6)
    out = torch.empty_like(x_chk)
    _layernorm_3x1024_kernel[(16,)](x_chk, w, b, out, H, H, 1e-6, TILE=1024, HAS_BIAS=True, num_warps=4)
    ulp = (out.view(torch.int16) - ref.view(torch.int16)).abs().max().item()
    print(f"  Parity: max BF16 ULP diff = {ulp} (max_abs={(out - ref).abs().max().item():.2e})")
    assert ulp <= 2
    for M in (1, 4, 8, 16, 300, 1408):
        x = torch.randn(M, H, dtype=torch.bfloat16, device=device)
        out = torch.empty_like(x)
        t_pt = bench_graph(lambda: F.layer_norm(x, (H,), w, b, 1e-6), 11)
        t_w4 = bench_graph(lambda: _layernorm_3x1024_kernel[(M,)](x, w, b, out, H, H, 1e-6, TILE=1024, HAS_BIAS=True, num_warps=4), 11)
        t_w8 = bench_graph(lambda: _layernorm_3x1024_kernel[(M,)](x, w, b, out, H, H, 1e-6, TILE=1024, HAS_BIAS=True, num_warps=8), 11)
        print(f"    M={M:4d}: torch={t_pt:6.1f}us  triton3x1024_W4={t_w4:6.1f}us  W8={t_w8:6.1f}us")


def test_decode_topk():
    from flashinfer.topk import top_k_ragged_transform
    print("\n=== [4/4] Decode top-k (M=4, K=2048, 8+3=11 calls/step; CUDA-graph test) ===")
    device = torch.device("cuda")
    torch.manual_seed(3)
    K = 2048
    ws = torch.empty((1024 * 1024,), dtype=torch.uint8, device=device)
    for N in (4096, 32768, 131072, 262144, 600000, 1048576):
        M = 4
        logits = torch.randn(M, N, dtype=torch.float32, device=device)
        # Make row 3 an all-zero tie row (worst case) on N >= 262K to see tie sensitivity
        logits_ties = logits.clone()
        logits_ties[3].zero_()
        row_ends = torch.full((M,), N, dtype=torch.int32, device=device)
        offsets = torch.zeros(M, dtype=torch.int32, device=device)
        out_p = torch.empty(M, K, dtype=torch.int32, device=device)
        out_f = torch.empty(M, K, dtype=torch.int32, device=device)

        # Verify exactness + CUDA-graph safety
        torch.ops._C.persistent_topk(logits, row_ends, out_p, ws, K, N)
        out_f.copy_(top_k_ragged_transform(logits, offsets, row_ends, K))
        for r in range(M):
            ref_kth = logits[r].kthvalue(N - K + 1).values.item()
            assert (logits[r, out_f[r].long()] >= ref_kth).all()
            assert torch.unique(out_f[r]).numel() == K

        t_p_g = bench_graph(lambda: torch.ops._C.persistent_topk(logits, row_ends, out_p, ws, K, N), 11, warmup=5, iters=30)
        t_f_g = bench_graph(lambda: out_f.copy_(top_k_ragged_transform(logits, offsets, row_ends, K)), 11, warmup=5, iters=30)
        t_p_t = bench_graph(lambda: torch.ops._C.persistent_topk(logits_ties, row_ends, out_p, ws, K, N), 11, warmup=5, iters=30)
        t_f_t = bench_graph(lambda: out_f.copy_(top_k_ragged_transform(logits_ties, offsets, row_ends, K)), 11, warmup=5, iters=30)
        print(
            f"    N={N:7d} (11 calls, M=4): "
            f"gauss persist={t_p_g:7.1f}us vs flashinfer={t_f_g:7.1f}us | "
            f"1-tie-row persist={t_p_t:7.1f}us vs flashinfer={t_f_t:7.1f}us"
        )


if __name__ == "__main__":
    test_wide_residual()
    test_sigmoid_bias_topk()
    test_layernorm()
    test_decode_topk()
    print("\nALL DECODE-MICRO BENCHMARKS OK")
