"""Verification & CUDA-graph benchmark suite for `moe-bookkeeping`.

Usage:
  # Offline CPU-only verification (ZERO GPU touch, safe while server is live):
  python3 test_moe_bookkeeping.py --cpu-check

  # Full GPU parity + CUDA graph + 31-layer microbenchmarks (requires free GPU):
  python3 test_moe_bookkeeping.py
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import torch


def _patch_triton_for_cpu() -> None:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as _tldevice
    import vllm.triton_utils as vtu

    vtu.triton = triton
    vtu.tl = tl
    vtu.tldevice = _tldevice
    vtu.HAS_TRITON = True


def _ref_align_cpu(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
    return_scatter_idx: bool = False,
):
    flat = topk_ids.reshape(-1).to(torch.int64).tolist()
    numel = len(flat)
    max_num_tokens_padded = numel + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_num_tokens_padded = (
            (max_num_tokens_padded + block_size - 1) // block_size
        ) * block_size
    if numel < num_experts:
        max_num_tokens_padded = min(numel * block_size, max_num_tokens_padded)
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size

    emap = expert_map.tolist() if expert_map is not None else None
    buckets: dict[int, list[int]] = {}
    scatter = []
    for idx, raw_e in enumerate(flat):
        e = raw_e if (0 <= raw_e < num_experts) else -1
        if e != -1 and emap is not None and ignore_invalid_experts:
            e = emap[e]
        if e >= 0:
            buckets.setdefault(e, []).append(idx)
            scatter.append(idx)
        else:
            scatter.append(-1)

    sorted_ids = [numel] * max_num_tokens_padded
    expert_ids = [-1] * max_num_m_blocks
    block = 0
    for e in sorted(buckets.keys()):
        routes = buckets[e]
        for start in range(0, len(routes), block_size):
            chunk = routes[start : start + block_size]
            expert_ids[block] = e
            base = block * block_size
            for j, r in enumerate(chunk):
                sorted_ids[base + j] = r
            block += 1

    if emap is not None and not ignore_invalid_experts:
        expert_ids = [emap[e] for e in expert_ids]

    res = (
        torch.tensor(sorted_ids, dtype=torch.int32),
        torch.tensor(expert_ids, dtype=torch.int32),
        torch.tensor([block * block_size], dtype=torch.int32),
    )
    if return_scatter_idx:
        return (*res, torch.tensor(scatter, dtype=torch.int32).view(numel, 1))
    return res


def _sim_triton_align_cpu(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
    return_scatter_idx: bool = False,
):
    """Exact bit-level Python simulation of `_triton_moe_align_block_size_small_kernel`."""
    flat = topk_ids.reshape(-1).to(torch.int64).tolist()
    numel = len(flat)
    P = 16
    while P < numel:
        P *= 2
    max_num_tokens_padded = numel + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_num_tokens_padded = (
            (max_num_tokens_padded + block_size - 1) // block_size
        ) * block_size
    if numel < num_experts:
        max_num_tokens_padded = min(numel * block_size, max_num_tokens_padded)
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size

    emap = expert_map.tolist() if expert_map is not None else None
    sentinel = 0x7FFFFFFF
    keys = []
    scatter = []
    for i in range(P):
        if i < numel:
            raw_e = flat[i]
            valid = 0 <= raw_e < num_experts
            e = int(raw_e) if valid else -1
            if valid and emap is not None and ignore_invalid_experts:
                e = emap[e]
                valid = e >= 0
            scatter.append(i if valid else -1)
            keys.append(((e << 16) | i) if valid else sentinel)
        else:
            keys.append(sentinel)

    skeys = sorted(keys)
    packed = [((k >> 16) << 16) | 1 for k in skeys]
    # Exact _seg_sum_packed_combine scan
    scanned = [packed[0]]
    for i in range(1, P):
        lhs, rhs = scanned[i - 1], packed[i]
        same = (lhs ^ rhs) < 65536
        scanned.append((rhs + (lhs & 0xFFFF)) if same else rhs)

    sorted_ids = [numel] * max_num_tokens_padded
    expert_ids = [-1] * max_num_m_blocks
    block_cumsum = 0
    for i in range(P):
        svalid = skeys[i] != sentinel
        se = skeys[i] >> 16
        sroute = skeys[i] & 0xFFFF
        rank_in_e = (scanned[i] & 0xFFFF) - 1
        pos_in_block = rank_in_e % block_size
        is_start = 1 if (svalid and pos_in_block == 0) else 0
        block_cumsum += is_start
        bid = block_cumsum - 1
        if svalid:
            sorted_ids[bid * block_size + pos_in_block] = sroute
        if is_start:
            expert_ids[bid] = se

    total_blocks = block_cumsum
    if emap is not None and not ignore_invalid_experts:
        expert_ids = [emap[e] for e in expert_ids]

    res = (
        torch.tensor(sorted_ids, dtype=torch.int32),
        torch.tensor(expert_ids, dtype=torch.int32),
        torch.tensor([total_blocks * block_size], dtype=torch.int32),
    )
    if return_scatter_idx:
        return (*res, torch.tensor(scatter, dtype=torch.int32).view(numel, 1))
    return res


def run_cpu_check() -> None:
    print("=== [CPU-CHECK 1/3] Bit-exact algorithm simulation (200 stress cases) ===")
    g = torch.Generator().manual_seed(42)
    cases = 0
    for num_experts in (8, 64, 512):
        for block_size in (1, 8, 16, 64):
            for numel in (1, 7, 10, 40, 80, 160, 320, 512):
                # Normal random + some invalid (-1 and >= num_experts)
                t = torch.randint(
                    -2, num_experts + 2, (numel,), generator=g, dtype=torch.int64
                )
                for pad in (False, True):
                    r0 = _ref_align_cpu(t, num_experts, block_size, pad_sorted_ids=pad)
                    s0 = _sim_triton_align_cpu(
                        t, num_experts, block_size, pad_sorted_ids=pad
                    )
                    for a, b in zip(r0, s0, strict=True):
                        assert torch.equal(a, b), f"Mismatch E={num_experts} B={block_size} N={numel}"
                    cases += 1

    # Pathological cases: all -1, single expert x 320, expert_map + scatter_idx
    for bs in (8, 16, 64):
        for t in (
            torch.full((40,), -1, dtype=torch.int32),
            torch.full((320,), 17, dtype=torch.int32),
            torch.tensor([511, 0, -1, 512, 0, 511, 256, -5], dtype=torch.int64),
        ):
            emap = torch.full((512,), -1, dtype=torch.int32)
            emap[::2] = torch.arange(256, dtype=torch.int32)
            for use_emap in (False, True):
                r = _ref_align_cpu(
                    t,
                    512,
                    bs,
                    expert_map=emap if use_emap else None,
                    ignore_invalid_experts=True,
                    return_scatter_idx=True,
                )
                s = _sim_triton_align_cpu(
                    t,
                    512,
                    bs,
                    expert_map=emap if use_emap else None,
                    ignore_invalid_experts=True,
                    return_scatter_idx=True,
                )
                for a, b in zip(r, s, strict=True):
                    assert torch.equal(a, b), "Pathological mismatch"
                cases += 1
    print(f"  OK {cases} randomized & pathological algorithm cases exact-matched!")

    print("\n=== [CPU-CHECK 2/3] sm_80 Triton + ptxas compilation & PTX ordering ===")
    _patch_triton_for_cpu()
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm.model_executor.layers.fused_moe import moe_align_block_size as align_mod
    from vllm.model_executor.layers.fused_moe import moe_fused_mul_sum as mulsum_mod
    from vllm.model_executor.layers.fused_moe.experts import (
        fused_humming_moe as humming_mod,
    )
    from vllm.models.mistral.mistral_large5.nvidia import moe as ml5_moe

    target = GPUTarget("cuda", 80, 32)

    def _compile(name, fn, sig, constexprs, num_warps, attrs=None, num_stages=1):
        src = ASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs)
        c = triton.compile(
            src,
            target=target,
            options={"num_warps": num_warps, "num_stages": num_stages},
        )
        ptx = c.asm["ptx"]
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as f:
            f.write(ptx)
            f.flush()
            r = subprocess.run(
                [
                    "/usr/local/cuda/bin/ptxas",
                    "-v",
                    "-arch=sm_80",
                    f.name,
                    "-o",
                    "/dev/null",
                ],
                capture_output=True,
                text=True,
            )
        assert r.returncode == 0, f"ptxas failed for {name}:\n{r.stderr}"
        m_reg = re.search(r"Used (\d+) registers", r.stderr)
        m_sp = re.search(
            r"(\d+) bytes spill stores, (\d+) bytes spill loads", r.stderr
        )
        regs = int(m_reg.group(1)) if m_reg else -1
        sp_s = int(m_sp.group(1)) if m_sp else 0
        sp_l = int(m_sp.group(2)) if m_sp else 0
        assert sp_s == 0 and sp_l == 0, f"Register spill in {name}: {sp_s}/{sp_l}"
        v4_ld = len(re.findall(r"ld\.global(?:\.\w+)*\.v4\.", ptx))
        v4_st = len(re.findall(r"st\.global(?:\.\w+)*\.v4\.", ptx))
        bars = len(re.findall(r"\bbar\.sync\b", ptx))
        print(
            f"  OK {name:42s} | regs={regs:3d} sp=0/0 smem={c.metadata.shared:5d}B "
            f"bar={bars:2d} v4ld={v4_ld:2d} v4st={v4_st:2d}"
        )
        return ptx, v4_ld, v4_st

    align_sig = {
        "topk_ids_ptr": "*i32",
        "expert_map_ptr": "*i32",
        "sorted_ids_ptr": "*i32",
        "expert_ids_ptr": "*i32",
        "num_tokens_post_pad_ptr": "*i32",
        "scatter_idx_ptr": "*i32",
        "numel": "i32",
        "num_experts": "i32",
        "max_num_tokens_padded": "i32",
        "max_num_m_blocks": "i32",
    }
    align_attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 1, 2, 3, 4, 5)}
    assert align_mod._SMALL_ALIGN_MAX_NUMEL == 160
    assert align_mod._SMALL_ALIGN_POW2S == (16, 32, 64, 128, 256)
    for P in align_mod._SMALL_ALIGN_POW2S:
        ptx, _, _ = _compile(
            f"align_small P={P:3d} B=8 W=1",
            align_mod._triton_moe_align_block_size_small_kernel,
            align_sig,
            {
                "P": P,
                "BLOCK_SIZE": 8,
                "HAS_EXPERT_MAP": False,
                "RETURN_SCATTER_IDX": False,
            },
            num_warps=1,
            attrs=align_attrs,
        )
        lines = ptx.splitlines()
        st_lines = [i for i, ln in enumerate(lines) if "st.global" in ln]
        bar_lines = [i for i, ln in enumerate(lines) if "bar.sync" in ln]
        assert bar_lines and st_lines[0] < bar_lines[-1] < st_lines[-1], (
            f"bar.sync ordering violated for P={P}"
        )

    ms_sig = {
        "inputs_ptr": "*bf16",
        "topk_weights_ptr": "*fp32",
        "outputs_ptr": "*bf16",
        "top_ids_ptr": "*i32",
        "expert_map_ptr": "*i32",
        "num_valid_tokens_ptr": "*i32",
    }
    ms_attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 1, 2, 3, 4, 5)}
    _, v4_ld, v4_st = _compile(
        "mul_sum H=768 SPLIT_K BK=256 W=1",
        mulsum_mod.moe_fused_mul_sum_kernel,
        ms_sig,
        {
            "has_topk_ids": True,
            "has_expert_map": False,
            "has_num_valid": False,
            "top_k": 10,
            "hidden_size": 768,
            "BLOCK_K": 256,
            "SPLIT_K": True,
        },
        num_warps=1,
        attrs=ms_attrs,
    )
    assert v4_ld == 10 and v4_st == 1, f"Expected 10 v4ld / 1 v4st, got {v4_ld}/{v4_st}"

    msn_attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 1, 2, 3, 4, 5, 6)}
    _, v4_ld, v4_st = _compile(
        "mul_sum_rmsnorm H=768 BK=1024 W=4",
        mulsum_mod.moe_fused_mul_sum_rms_norm_kernel,
        {**ms_sig, "rms_norm_weight_ptr": "*bf16", "rms_norm_eps": "fp32"},
        {
            "has_topk_ids": True,
            "has_expert_map": False,
            "has_num_valid": False,
            "top_k": 10,
            "hidden_size": 768,
            "BLOCK_K": 1024,
        },
        num_warps=4,
        attrs=msn_attrs,
    )
    assert v4_ld == 11 and v4_st == 1, f"Expected 11 v4ld / 1 v4st, got {v4_ld}/{v4_st}"

    print("\n=== [CPU-CHECK 3/3] MistralLatentMoE hook attachment guards ===")

    def _mock_moe(exp, tp=1, ep=1, dp=1, latent=768):
        m = object.__new__(ml5_moe.MistralLatentMoE)
        m._fused_routed_norm = False
        m.latent_size = latent
        m.routed_expert_norm = SimpleNamespace(
            has_weight=True,
            variance_size_override=None,
            weight=torch.ones(latent, dtype=torch.bfloat16),
            variance_epsilon=1e-6,
        )
        p = SimpleNamespace(tp_size=tp, ep_size=ep, dp_size=dp, pcp_size=1, sp_size=1)
        m.experts = SimpleNamespace(
            routed_experts=SimpleNamespace(
                quant_method=SimpleNamespace(
                    moe_kernel=SimpleNamespace(fused_experts=exp)
                )
            ),
            moe_config=SimpleNamespace(moe_parallel_config=p),
        )
        return m

    exp = object.__new__(humming_mod.HummingIndexedExperts)
    exp.post_gemm2_hook = None
    exp.post_sum_rms_norm = None
    m_ok = _mock_moe(exp)
    ml5_moe.MistralLatentMoE.process_weights_after_loading(m_ok)
    assert m_ok._fused_routed_norm and exp.post_sum_rms_norm is m_ok.routed_expert_norm

    for bad_kw in ({"tp": 2}, {"ep": 2}, {"dp": 2}, {"latent": 8192}):
        exp_b = object.__new__(humming_mod.HummingIndexedExperts)
        exp_b.post_gemm2_hook = None
        exp_b.post_sum_rms_norm = None
        mb = _mock_moe(exp_b, **bad_kw)
        ml5_moe.MistralLatentMoE.process_weights_after_loading(mb)
        assert not mb._fused_routed_norm and exp_b.post_sum_rms_norm is None

    # Verify summary counter & post_gemm2_hook/post_sum_rms_norm mutual exclusion
    assert len(ml5_moe._FUSED_ROUTED_NORM_ATTACHED) >= 1
    assert len(ml5_moe._FUSED_ROUTED_NORM_SEEN) >= 5
    ml5_moe._maybe_log_fused_routed_norm_summary()
    assert ml5_moe._FUSED_ROUTED_NORM_LOGGED is True

    print("  OK all CPU-only checks passed!\nALL CPU-CHECK OK")


def _compare_align_outputs(
    ref_sorted: torch.Tensor,
    ref_expert: torch.Tensor,
    ref_ntok: torch.Tensor,
    got_sorted: torch.Tensor,
    got_expert: torch.Tensor,
    got_ntok: torch.Tensor,
    block_size: int,
    numel: int,
    desc: str,
) -> None:
    assert torch.equal(ref_ntok, got_ntok), f"{desc}: num_tokens_post_pad {got_ntok} != {ref_ntok}"
    assert torch.equal(ref_expert, got_expert), f"{desc}: expert_ids mismatch"
    n_pad = int(ref_ntok.item())
    assert n_pad % block_size == 0
    rs = ref_sorted.cpu()
    gs = got_sorted.cpu()
    # Trailing tail past n_pad must be exact numel everywhere
    assert torch.equal(rs[n_pad:], gs[n_pad:]), f"{desc}: sorted_ids tail mismatch"
    assert (gs[n_pad:] == numel).all(), f"{desc}: tail not filled with numel"
    # Per-expert blocks: exact same multiset of route IDs per expert, and each
    # expert's routes are contiguous at the start of its allocated blocks with
    # numel padding at the end of its last block.
    exp_cpu = ref_expert.cpu().tolist()
    n_blocks = n_pad // block_size
    b = 0
    while b < n_blocks:
        e = exp_cpu[b]
        b_end = b + 1
        while b_end < n_blocks and exp_cpu[b_end] == e:
            b_end += 1
        r_slice = rs[b * block_size : b_end * block_size]
        g_slice = gs[b * block_size : b_end * block_size]
        r_valid = sorted(x for x in r_slice.tolist() if x != numel)
        g_valid = [x for x in g_slice.tolist() if x != numel]
        assert sorted(g_valid) == r_valid, (
            f"{desc}: expert {e} routes mismatch: got {g_valid[:10]} vs ref {r_valid[:10]}"
        )
        # Valid routes must be packed at front, followed by numel padding
        n_v = len(g_valid)
        assert g_slice[:n_v].tolist() == g_valid, f"{desc}: expert {e} not front-packed"
        assert (g_slice[n_v:] == numel).all(), f"{desc}: expert {e} trailing pad corrupt"
        b = b_end


def _time_cuda_graph(fn, reps: int = 31, warmup: int = 10, iters: int = 200) -> float:
    """Capture `reps` calls of `fn()` in a CUDA graph and return median us for `reps` calls."""
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g.replay()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def run_gpu_tests() -> None:
    assert torch.cuda.is_available(), "CUDA required (or pass --cpu-check)"
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe import moe_align_block_size as align_mod
    from vllm.model_executor.layers.fused_moe import moe_fused_mul_sum as mulsum_mod
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral_large5.nvidia import moe as ml5_moe
    from vllm.models.mistral.mistral_large5.nvidia import wide_residual as wide_mod

    device = torch.device("cuda")
    torch.manual_seed(123)

    print("=== [GPU 1/4] moe_align_block_size parity vs ops.moe_align_block_size ===")

    def _cpp_align(topk_ids, block_size, num_experts, expert_map=None, pad_sorted_ids=False, ignore_invalid_experts=False, return_scatter_idx=False):
        from vllm.triton_utils import triton
        from vllm.utils.math_utils import round_up

        scatter_idx = (
            torch.empty((topk_ids.numel(), 1), dtype=torch.int32, device=device)
            if return_scatter_idx
            else None
        )
        max_p = topk_ids.numel() + num_experts * (block_size - 1)
        if pad_sorted_ids:
            max_p = round_up(max_p, block_size)
        if topk_ids.numel() < num_experts:
            max_p = min(topk_ids.numel() * block_size, max_p)
        s_ids = torch.empty((max_p,), dtype=torch.int32, device=device)
        e_ids = torch.empty((triton.cdiv(max_p, block_size),), dtype=torch.int32, device=device)
        ntok = torch.empty((1,), dtype=torch.int32, device=device)
        ops.moe_align_block_size(
            topk_ids, num_experts, block_size, s_ids, e_ids, ntok,
            expert_map if ignore_invalid_experts else None, scatter_idx,
        )
        if expert_map is not None and not ignore_invalid_experts:
            e_ids = expert_map[e_ids]
        return (s_ids, e_ids, ntok, scatter_idx) if return_scatter_idx else (s_ids, e_ids, ntok)

    checked = 0
    for M in (1, 2, 4, 8, 16, 17, 32, 48, 52):
        for bs in (8, 16, 64):
            for dtype in (torch.int32, torch.int64):
                topk_ids = torch.randint(0, 512, (M, 10), dtype=dtype, device=device)
                # Inject a few -1 padding slots on M >= 4
                if M >= 4:
                    topk_ids[-1, :3] = -1
                ref = _cpp_align(topk_ids, bs, 512, ignore_invalid_experts=True)
                got = align_mod.moe_align_block_size(
                    topk_ids, bs, 512, ignore_invalid_experts=True
                )
                _compare_align_outputs(*ref, *got, bs, topk_ids.numel(), f"M={M} bs={bs} {dtype}")
                checked += 1

    # Edge cases: all -1, single expert, expert_map + scatter_idx, pad_sorted_ids, small E=64
    emap = torch.full((512,), -1, dtype=torch.int32, device=device)
    emap[::2] = torch.arange(256, dtype=torch.int32, device=device)
    edge_tensors = [
        ("all_invalid", torch.full((4, 10), -1, dtype=torch.int32, device=device), 512, 8),
        ("single_expert_320", torch.full((32, 10), 42, dtype=torch.int32, device=device), 512, 8),
        ("small_E64_M16", torch.randint(0, 64, (16, 10), dtype=torch.int32, device=device), 64, 8),
        ("single_route", torch.tensor([[123]], dtype=torch.int32, device=device), 512, 8),
        ("oob_and_neg", torch.tensor([[-1, 512, 0, 511, 999999, 0, -5, 17, 17, 17]], dtype=torch.int64, device=device), 512, 8),
    ]
    for name, t, E, bs in edge_tensors:
        em = emap if E == 512 else None
        for use_em in ([False, True] if em is not None else [False]):
            for ret_sc in (False, True):
                for pad in (False, True):
                    ref = _cpp_align(
                        t, bs, E,
                        expert_map=em if use_em else None,
                        pad_sorted_ids=pad,
                        ignore_invalid_experts=True,
                        return_scatter_idx=ret_sc,
                    )
                    got = align_mod.moe_align_block_size(
                        t, bs, E,
                        expert_map=em if use_em else None,
                        pad_sorted_ids=pad,
                        ignore_invalid_experts=True,
                        return_scatter_idx=ret_sc,
                    )
                    _compare_align_outputs(*ref[:3], *got[:3], bs, t.numel(), f"{name} em={use_em} sc={ret_sc} pad={pad}")
                    if ret_sc:
                        assert torch.equal(ref[3], got[3]), f"{name} scatter_idx mismatch"
                    checked += 1
    print(f"  OK {checked} GPU moe_align_block_size parity cases passed!")

    print("\n=== [GPU 2/4] moe_fused_mul_sum & fused RMSNorm parity (incl. NaN poison) ===")
    for M in (1, 4, 8, 16, 32, 64, 128):
        for H in (768, 1024, 3072):
            x = torch.randn((M, 10, H), dtype=torch.bfloat16, device=device)
            w = torch.rand((M, 10), dtype=torch.float32, device=device)
            ids = torch.randint(0, 512, (M, 10), dtype=torch.int32, device=device)
            # Poison skipped route with NaN in BOTH inputs and weights!
            if M >= 2:
                ids[0, 3] = -1
                x[0, 3, :] = float("nan")
                w[0, 3] = float("nan")
            # All-padding last row when M >= 4
            if M >= 4:
                ids[-1, :] = -1
                x[-1, :, :] = float("nan")
                w[-1, :] = float("nan")

            # FP32 reference
            valid = ids >= 0
            x_clean = torch.where(valid.unsqueeze(-1), x.float(), 0.0)
            w_clean = torch.where(valid, w.float(), 0.0)
            ref_sum = (x_clean * w_clean.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)

            out_standalone = torch.full((M, H), 123.0, dtype=torch.bfloat16, device=device)
            mulsum_mod.moe_fused_mul_sum(x, w, outputs=out_standalone, topk_ids=ids)
            real_rows = M - 1 if M >= 4 else M
            assert not torch.isnan(out_standalone[:real_rows]).any()
            # Compare bit-identically against stock BK=512 W=2 config (same FP32 FMA order)
            out_stock = torch.full((M, H), 123.0, dtype=torch.bfloat16, device=device)
            mulsum_mod.moe_fused_mul_sum_kernel[(M,)](
                x, w, out_stock, ids, None, None,
                True, False, False, 10, H, 512, False,
                num_warps=2, num_stages=3,
            )
            assert torch.equal(out_standalone[:real_rows], out_stock[:real_rows]), (
                f"Standalone M={M} H={H} not bit-identical to stock mul_sum"
            )
            max_err = (out_standalone[:real_rows].float() - ref_sum[:real_rows].float()).abs().max().item()
            assert max_err <= 2e-2, f"Standalone M={M} H={H} max_err={max_err}"
            if M >= 4:
                assert (out_standalone[-1] == 123.0).all(), "All-padding row was modified!"

            # Fused mul_sum + RMSNorm vs separate vLLM RMSNorm(standalone)
            norm = RMSNorm(H, eps=1e-6).to(device=device, dtype=torch.bfloat16)
            norm.weight.data.uniform_(0.5, 1.5)
            ref_normed = norm(out_standalone[:real_rows].clone())
            out_fused = torch.full((M, H), 123.0, dtype=torch.bfloat16, device=device)
            mulsum_mod.moe_fused_mul_sum(
                x, w, outputs=out_fused, topk_ids=ids,
                rms_norm_weight=norm.weight.data, rms_norm_eps=norm.variance_epsilon,
            )
            assert not torch.isnan(out_fused[:real_rows]).any()
            # Compare in ULP of bfloat16 (max <= 1 ULP!)
            diff_ulp = (
                out_fused[:real_rows].view(torch.int16).to(torch.int32)
                - ref_normed.view(torch.int16).to(torch.int32)
            ).abs().max().item()
            assert diff_ulp <= 1, f"Fused RMSNorm M={M} H={H} diff_ulp={diff_ulp}"
            if M >= 4:
                assert (out_fused[-1] == 123.0).all(), "Fused all-padding row was modified!"
    print("  OK all standalone & fused mul_sum+RMSNorm parity cases passed (<= 1 ULP, NaN-safe)!")

    print("\n=== [GPU 3/4] CUDA Graph capture & dynamic-routing replay ===")
    M, H = 32, 768
    g_ids = torch.randint(0, 512, (M, 10), dtype=torch.int32, device=device)
    g_x = torch.randn((M, 10, H), dtype=torch.bfloat16, device=device)
    g_w = torch.rand((M, 10), dtype=torch.float32, device=device)
    g_norm = RMSNorm(H, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    g_norm.weight.data.uniform_(0.5, 1.5)
    g_out = torch.empty((M, H), dtype=torch.bfloat16, device=device)

    # Warmup
    s_ids, e_ids, ntok = align_mod.moe_align_block_size(g_ids, 8, 512, ignore_invalid_experts=True)
    mulsum_mod.moe_fused_mul_sum(g_x, g_w, outputs=g_out, topk_ids=g_ids, rms_norm_weight=g_norm.weight.data, rms_norm_eps=1e-6)
    torch.cuda.synchronize()

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        c_s, c_e, c_n = align_mod.moe_align_block_size(g_ids, 8, 512, ignore_invalid_experts=True)
        mulsum_mod.moe_fused_mul_sum(g_x, g_w, outputs=g_out, topk_ids=g_ids, rms_norm_weight=g_norm.weight.data, rms_norm_eps=1e-6)

    for label, new_ids in [
        ("random_2", torch.randint(0, 512, (M, 10), dtype=torch.int32, device=device)),
        ("all_same_expert", torch.full((M, 10), 7, dtype=torch.int32, device=device)),
        ("all_padding", torch.full((M, 10), -1, dtype=torch.int32, device=device)),
    ]:
        g_ids.copy_(new_ids)
        g_x.normal_()
        g_out.zero_()
        cg.replay()
        torch.cuda.synchronize()
        ref = _cpp_align(g_ids, 8, 512, ignore_invalid_experts=True)
        _compare_align_outputs(*ref, c_s, c_e, c_n, 8, g_ids.numel(), f"cudagraph_{label}")
        if label != "all_padding":
            tmp = mulsum_mod.moe_fused_mul_sum(g_x, g_w, topk_ids=g_ids)
            ref_o = g_norm(tmp)
            ulp = (g_out.view(torch.int16).to(torch.int32) - ref_o.view(torch.int16).to(torch.int32)).abs().max().item()
            assert ulp <= 1, f"cudagraph_{label} ulp={ulp}"
    print("  OK CUDA graph capture + 3 routing-distribution replays exact-matched!")

    print("\n=== [GPU 4/4] 31-layer CUDA-graph microbenchmarks (Mistral 5 Nano shapes) ===")
    print("  4a. moe_align_block_size (E=512, K=10, B=8) — total us for 31 calls:")
    for M in (1, 4, 8, 16, 32):
        ids = torch.randint(0, 512, (M, 10), dtype=torch.int32, device=device)
        t_cpp = _time_cuda_graph(lambda: _cpp_align(ids, 8, 512, ignore_invalid_experts=True), reps=31)
        t_tri = _time_cuda_graph(lambda: align_mod.moe_align_block_size(ids, 8, 512, ignore_invalid_experts=True), reps=31)
        extra = ""
        if M in (16, 32):
            from vllm.triton_utils import triton
            P = max(16, triton.next_power_of_2(M * 10))
            max_p = min(M * 10 * 8, M * 10 + 512 * 7)
            s_buf = torch.empty((max_p,), dtype=torch.int32, device=device)
            e_buf = torch.empty((triton.cdiv(max_p, 8),), dtype=torch.int32, device=device)
            n_buf = torch.empty((1,), dtype=torch.int32, device=device)
            w_strs = []
            for nw in (1, 2, 4):
                tw = _time_cuda_graph(
                    lambda nw=nw: align_mod._triton_moe_align_block_size_small_kernel[(1,)](
                        ids, ids, s_buf, e_buf, n_buf, s_buf,
                        M * 10, 512, max_p, e_buf.size(0),
                        P=P, BLOCK_SIZE=8, HAS_EXPERT_MAP=False, RETURN_SCATTER_IDX=False,
                        num_warps=nw, num_stages=1,
                    ),
                    reps=31,
                )
                w_strs.append(f"W{nw}={tw:.1f}")
            extra = "  [" + " ".join(w_strs) + "]"
        print(f"    M={M:2d} (numel={M*10:3d}): C++={t_cpp:6.1f} us  Triton={t_tri:6.1f} us  delta={t_tri - t_cpp:+6.1f} us ({t_cpp/t_tri:.2f}x){extra}")

    print("  4b. moe_fused_mul_sum + routed_expert_norm (H=768, K=10, bf16) — total us for 31 calls:")
    norm768 = RMSNorm(768, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    for M in (1, 4, 8, 16, 32, 128):
        x = torch.randn((M, 10, 768), dtype=torch.bfloat16, device=device)
        w = torch.rand((M, 10), dtype=torch.float32, device=device)
        ids = torch.randint(0, 512, (M, 10), dtype=torch.int32, device=device)
        out = torch.empty((M, 768), dtype=torch.bfloat16, device=device)

        # Emulate stock -r4 config: BK=512 W=2 + separate RMSNorm
        def _stock():
            mulsum_mod.moe_fused_mul_sum_kernel[(M,)](
                x, w, out, ids, None, None,
                True, False, False, 10, 768, 512, False,
                num_warps=2, num_stages=3,
            )
            norm768(out)

        def _split_plus_norm():
            mulsum_mod.moe_fused_mul_sum(x, w, outputs=out, topk_ids=ids)
            norm768(out)

        def _fused_w4():
            mulsum_mod.moe_fused_mul_sum_rms_norm_kernel[(M,)](
                x, w, out, ids, None, None, norm768.weight.data, 1e-6,
                True, False, False, 10, 768, 1024, num_warps=4, num_stages=1,
            )

        def _fused_w8():
            mulsum_mod.moe_fused_mul_sum_rms_norm_kernel[(M,)](
                x, w, out, ids, None, None, norm768.weight.data, 1e-6,
                True, False, False, 10, 768, 1024, num_warps=8, num_stages=1,
            )

        t_st = _time_cuda_graph(_stock, reps=31)
        t_sp = _time_cuda_graph(_split_plus_norm, reps=31)
        t_f4 = _time_cuda_graph(_fused_w4, reps=31)
        t_f8 = _time_cuda_graph(_fused_w8, reps=31)
        print(
            f"    M={M:3d}: stock+norm={t_st:6.1f} us  fast+norm={t_sp:6.1f} us  "
            f"fused(W=4)={t_f4:6.1f} us ({t_f4 - t_st:+6.1f})  fused(W=8)={t_f8:6.1f} us ({t_f8 - t_st:+6.1f})"
        )

    print("  4c. Component 3 read-only audit: wide_read_rms_norm (73 calls) & sigmoid_bias_topk (31 calls):")
    for M in (4, 32):
        streams = torch.randn((M, 3 * 3072), dtype=torch.bfloat16, device=device)
        upd = torch.randn((M, 3072), dtype=torch.bfloat16, device=device)
        upd2 = torch.randn((M, 3072), dtype=torch.bfloat16, device=device)
        out1 = torch.empty((M, 3072), dtype=torch.bfloat16, device=device)
        out2 = torch.empty((M, 3072), dtype=torch.bfloat16, device=device)
        nstr = torch.empty_like(streams)
        rl1 = torch.zeros(3, dtype=torch.float32, device=device)
        rl2 = torch.zeros(3, dtype=torch.float32, device=device)
        wl = torch.zeros(3, dtype=torch.float32, device=device)
        retl = torch.zeros(3, dtype=torch.float32, device=device)
        w1 = torch.ones(3072, dtype=torch.bfloat16, device=device)
        w2 = torch.ones(3072, dtype=torch.bfloat16, device=device)
        res = []
        for nw in (4, 8, 16):
            t_w = _time_cuda_graph(
                lambda nw=nw: wide_mod._fused_wide_read_rms_norm_kernel[(M,)](
                    streams, rl1, w1, out1, streams, streams,
                    rl2, w2, out2, streams, streams,
                    upd, upd2, wl, retl, nstr,
                    M, 3 * 3072, 3072, 3072, 3072, 3072,
                    1e-6, 1e-6, 0.5,
                    NUM_STREAMS=3, HIDDEN_SIZE=3072, BLOCK_SIZE=4096,
                    STORE_NORMED=True, QUANTIZE=False,
                    READ2=True, STORE_NORMED2=True, QUANTIZE2=False,
                    WRITE=True, EXTRA_UPDATE=True, launch_pdl=False,
                    num_warps=nw, enable_fp_fusion=False,
                ),
                reps=73,
            )
            res.append(f"W={nw:2d}:{t_w:6.1f}us")
        print(f"    wide_write_read2_norm M={M:2d} (73 calls): " + "  ".join(res))

        logits = torch.randn((M, 512), dtype=torch.float32, device=device)
        bias = torch.randn((512,), dtype=torch.float32, device=device)
        tk_w = torch.empty((M, 10), dtype=torch.float32, device=device)
        tk_i = torch.empty((M, 10), dtype=torch.int32, device=device)
        is_pad = torch.zeros((M,), dtype=torch.bool, device=device)
        res_tk = []
        for bit in (True, False):
            for nw in (1, 2, 4):
                t_tk = _time_cuda_graph(
                    lambda bit=bit, nw=nw: ml5_moe._sigmoid_bias_topk_kernel[(M,)](
                        logits, bias, tk_w, tk_i, is_pad, 512, 1.0,
                        NUM_EXPERTS=512, TOPK=10, BIAS_ON_LOGITS=True,
                        BLOCK_E=512, BLOCK_K=16, BITONIC=bit, HAS_PADDING=True,
                        num_warps=nw,
                    ),
                    reps=31,
                )
                res_tk.append(f"b{int(bit)}/W{nw}:{t_tk:5.1f}us")
        print(f"    sigmoid_bias_topk     M={M:2d} (31 calls): " + "  ".join(res_tk))

    print("\nALL GPU TESTS OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if args.cpu_check:
        run_cpu_check()
    else:
        run_gpu_tests()


if __name__ == "__main__":
    main()
