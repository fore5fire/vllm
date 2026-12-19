"""Verification & CUDA-graph benchmark suite for `draft-head` (`mtp.py`).

Usage:
  # Offline CPU-only verification (ZERO GPU touch, safe while server is live):
  python3 test_draft_head.py --cpu-check

  # Full GPU parity + CUDA graph benchmark of bf16/mxfp8/int4/int4_asym x full/shortlist:
  python3 test_draft_head.py
"""

from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

import torch


def _unpack_qweight_kn(qweight_kn: torch.Tensor) -> torch.Tensor:
    """Inverse of `pack_rows`: `[k//8, n]` int32 -> `[k, n]` uint8 (0..15)."""
    k8, n = qweight_kn.shape
    u = qweight_kn.to(torch.int64) & 0xFFFFFFFF
    out = torch.empty((k8 * 8, n), dtype=torch.int32, device=qweight_kn.device)
    for i in range(8):
        out[i::8, :] = ((u >> (4 * i)) & 0xF).to(torch.int32)
    return out


def run_cpu_check() -> None:
    from vllm.model_executor.layers.quantization.utils import (
        marlin_utils,
        quant_utils,
    )
    from vllm.models.mistral.mistral_large5.nvidia import mtp

    print("=== [CPU-CHECK 1/3] Bit-exact GPTQ 4-bit packing vs quant_utils.pack_rows ===")
    g = torch.Generator().manual_seed(42)
    for n, k in ((64, 128), (256, 3072)):
        for gs in (32, 64, 128):
            w = torch.randn((n, k), generator=g, dtype=torch.bfloat16) * 0.05
            # Inject all-zero groups, huge outliers, and strictly-positive/negative groups.
            w[0, :gs] = 0.0
            w[1, :gs] = torch.linspace(0.5, 2.0, gs, dtype=torch.bfloat16)
            w[2, :gs] = -torch.linspace(0.5, 2.0, gs, dtype=torch.bfloat16)
            w[3, 0] = 5.0

            # Symmetric uint4b8
            qw_nk, sc_ng = mtp._quantize_chunk_uint4b8(w, gs)
            assert qw_nk.shape == (n, k // 8) and qw_nk.dtype == torch.int32
            assert sc_ng.shape == (n, k // gs) and sc_ng.dtype == torch.bfloat16
            qw_kn = qw_nk.T.contiguous()
            unpacked_kn = _unpack_qweight_kn(qw_kn)
            assert unpacked_kn.min() >= 0 and unpacked_kn.max() <= 15
            # Verify pack_rows bit-identity
            repacked = quant_utils.pack_rows(unpacked_kn, 4, k, n)
            assert torch.equal(qw_kn, repacked), f"pack_rows mismatch uint4b8 {n}x{k} g={gs}"
            # Verify all-zero row reconstructs to exact 0.0 (no NaN)
            deq = (unpacked_kn.T.float() - 8.0) * sc_ng.float().repeat_interleave(gs, dim=1)
            assert torch.isfinite(deq).all()
            assert (deq[0, :gs] == 0.0).all()
            # Verify marlin_permute_scales shape
            ms = marlin_utils.marlin_permute_scales(sc_ng.T.contiguous(), k, n, gs)
            assert ms.shape == (k // gs, n) and ms.dtype == torch.bfloat16

            # Asymmetric uint4
            qw_a, sc_a, zp_a = mtp._quantize_chunk_uint4_asym(w, gs)
            assert qw_a.shape == (n, k // 8) and sc_a.shape == (n, k // gs)
            assert zp_a.shape == (n, k // gs) and zp_a.min() >= 0 and zp_a.max() <= 15
            qw_a_kn = qw_a.T.contiguous()
            unp_a = _unpack_qweight_kn(qw_a_kn)
            assert torch.equal(qw_a_kn, quant_utils.pack_rows(unp_a, 4, k, n))
            deq_a = (
                unp_a.T.float() - zp_a.float().repeat_interleave(gs, dim=1)
            ) * sc_a.float().repeat_interleave(gs, dim=1)
            assert torch.isfinite(deq_a).all()
            assert (deq_a[0, :gs] == 0.0).all()
            # Strictly positive/negative groups must not saturate badly
            assert (deq_a[1, :gs] - w[1, :gs].float()).abs().max() < 0.15
            assert (deq_a[2, :gs] - w[2, :gs].float()).abs().max() < 0.15
            mzp = marlin_utils.marlin_zero_points(zp_a.T.contiguous(), k // gs, n, 4)
            assert mzp.shape == (k // gs, n // 8) and mzp.dtype == torch.int32
    print("  OK all uint4b8 and uint4_asym packing, scale/zp permute & edge cases matched!")

    print("\n=== [CPU-CHECK 2/3] Shortlist validation & safety guards ===")

    def _mock_mtp(allow_shortlist: bool, org_vocab: int = 262144):
        m = object.__new__(mtp.MistralLarge5MTP)
        m._allow_draft_shortlist = allow_shortlist
        m.logits_processor = SimpleNamespace(
            org_vocab_size=org_vocab, soft_cap=None, scale=1.0, logits_as_input=False
        )
        return m

    saved = os.environ.get("VLLM_MTP_DRAFT_SHORTLIST")
    try:
        m_ok = _mock_mtp(True)
        for env_v, expected in [
            ("", 262144),
            ("0", 262144),
            ("65536", 65536),
            ("131072", 131072),
            ("512", 262144),       # < 1024 rejected
            ("65537", 262144),     # not multiple of 64 rejected
            ("bad", 262144),       # non-int rejected
            ("300000", 262144),    # >= full_n returns full_n
        ]:
            os.environ["VLLM_MTP_DRAFT_SHORTLIST"] = env_v
            got = m_ok._resolve_draft_shortlist(262144)
            assert got == expected, f"env={env_v!r}: got {got} != {expected}"

        m_block = _mock_mtp(False)
        os.environ["VLLM_MTP_DRAFT_SHORTLIST"] = "65536"
        assert m_block._resolve_draft_shortlist(262144) == 262144
    finally:
        if saved is None:
            os.environ.pop("VLLM_MTP_DRAFT_SHORTLIST", None)
        else:
            os.environ["VLLM_MTP_DRAFT_SHORTLIST"] = saved
    print("  OK shortlist bounds, alignment, and probabilistic/watermark guards verified!")

    print("\n=== [CPU-CHECK 3/3] sm_80 Marlin quant type capability check ===")
    from vllm.scalar_type import scalar_types

    no_zp = marlin_utils.query_marlin_supported_quant_types(False, True, 80)
    with_zp = marlin_utils.query_marlin_supported_quant_types(True, True, 80)
    assert scalar_types.uint4b8 in no_zp
    assert scalar_types.uint4 in with_zp
    assert 32 in marlin_utils.MARLIN_SUPPORTED_GROUP_SIZES
    assert 64 in marlin_utils.MARLIN_SUPPORTED_GROUP_SIZES
    assert 128 in marlin_utils.MARLIN_SUPPORTED_GROUP_SIZES
    print(f"  OK sm_80 Marlin supports uint4b8 & uint4 at g in {marlin_utils.MARLIN_SUPPORTED_GROUP_SIZES}")
    print("\nALL CPU-CHECK OK")


def _time_graph(fn, reps: int = 3, warmup: int = 10, iters: int = 100) -> float:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def run_gpu_tests() -> None:
    assert torch.cuda.is_available(), "CUDA required (or pass --cpu-check)"
    from vllm.models.mistral.mistral_large5.nvidia import mtp

    device = torch.device("cuda")
    torch.manual_seed(0)

    print("=== [GPU 1/2] Exact Marlin dequant & argmax parity (all modes + graph replay) ===")
    n_test, k_test = 8192, 3072
    w_bf16 = torch.randn((n_test, k_test), dtype=torch.bfloat16, device=device) * 0.04
    # Plant clear winners in rows [0..4095] so both full & shortlist=4096 hit exact top-1
    h = torch.randn((8, k_test), dtype=torch.bfloat16, device=device)
    winners = torch.tensor([17, 512, 1025, 2047, 3001, 4095, 7, 1337], device=device)
    for r, wid in enumerate(winners.tolist()):
        h[r] = (w_bf16[wid].float() * 4.0 + h[r].float() * 0.2).to(torch.bfloat16)
    ref_full = torch.nn.functional.linear(h, w_bf16).float()
    ref_rms = ref_full.pow(2).mean().sqrt().item()

    for mode, shortlist in [
        ("mxfp8", 0),
        ("int4", 0),
        ("int4_g64", 0),
        ("int4_g128", 0),
        ("int4_asym", 0),
        ("bf16", 4096),
        ("mxfp8", 4096),
        ("int4", 4096),
    ]:
        os.environ["VLLM_MTP_DRAFT_HEAD"] = mode
        os.environ["VLLM_MTP_DRAFT_SHORTLIST"] = str(shortlist)
        m = object.__new__(mtp.MistralLarge5MTP)
        m._allow_draft_shortlist = True
        m.lm_head = SimpleNamespace(weight=w_bf16, tp_size=1, bias=None)
        m.logits_processor = SimpleNamespace(
            org_vocab_size=n_test, soft_cap=None, scale=1.0, logits_as_input=False
        )
        out = m.compute_logits(h)
        exp_n = shortlist if shortlist > 0 else n_test
        assert out is not None and out.shape == (8, exp_n), f"{mode}/{shortlist}: {out.shape}"
        ref_slice = ref_full[:, :exp_n]
        rms_err = (out.float() - ref_slice).pow(2).mean().sqrt().item() / ref_rms * 100.0
        top1_ok = torch.equal(out.argmax(dim=-1), winners)
        assert top1_ok, f"{mode}/{shortlist}: argmax mismatch {out.argmax(dim=-1)} vs {winners}"
        # Verify CUDA graph replay matches eager
        h_buf = h.clone()
        out_eager = m.compute_logits(h_buf)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = m.compute_logits(h_buf)
        h_buf.copy_(torch.randn_like(h_buf))
        g.replay()
        out_eager2 = m.compute_logits(h_buf)
        assert torch.allclose(out_g, out_eager2, atol=1e-2, rtol=1e-2), f"{mode} graph mismatch"
        print(f"  OK {mode:10s} shortlist={shortlist:6d} | shape={tuple(out.shape)} rms_err={rms_err:5.2f}% top1=8/8 graph=OK")

    print("\n=== [GPU 2/2] Full 262,144 x 3,072 drafter head benchmark (3 passes in 1 CUDA graph) ===")
    w_big = torch.randn((262144, 3072), dtype=torch.bfloat16, device=device) * 0.03
    for m_rows in (1, 8):
        x = torch.randn((m_rows, 3072), dtype=torch.bfloat16, device=device)
        print(f"\n  M={m_rows} rows (3 drafter passes per step):")
        t_bf16 = _time_graph(lambda: torch.nn.functional.linear(x, w_big), reps=3)
        print(f"    {'bf16':10s} {'262144':>6s} | 3-pass={t_bf16:7.1f} us ({t_bf16/3:5.1f} us/pass) | extra=0.00 GiB")
        for mode, sl in [
            ("mxfp8", 0),
            ("int4", 0),
            ("int4_g64", 0),
            ("int4_g128", 0),
            ("int4_asym", 0),
            ("mxfp8", 131072),
            ("int4", 131072),
            ("mxfp8", 65536),
            ("int4", 65536),
        ]:
            os.environ["VLLM_MTP_DRAFT_HEAD"] = mode
            os.environ["VLLM_MTP_DRAFT_SHORTLIST"] = str(sl)
            m = object.__new__(mtp.MistralLarge5MTP)
            m._allow_draft_shortlist = True
            m.lm_head = SimpleNamespace(weight=w_big, tp_size=1, bias=None)
            m.logits_processor = SimpleNamespace(
                org_vocab_size=262144, soft_cap=None, scale=1.0, logits_as_input=False
            )
            m.compute_logits(x)
            p = m.__dict__["_draft_head_packed"]
            nb = p[1].nbytes + (p[2].nbytes if p[2] is not None else 0) + (p[3].nbytes if p[3] is not None else 0)
            t3 = _time_graph(lambda m=m: m.compute_logits(x), reps=3)
            print(f"    {mode:10s} {sl or 262144:6d} | 3-pass={t3:7.1f} us ({t3/3:5.1f} us/pass) | extra={nb/2**30:4.2f} GiB")
            del m, p
            torch.cuda.empty_cache()

    print("\nALL GPU TESTS OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-check", action="store_true")
    args = ap.parse_args()
    if args.cpu_check:
        run_cpu_check()
    else:
        run_gpu_tests()


if __name__ == "__main__":
    main()
