#!/usr/bin/env python3
"""CPU + GPU verification for FLA prefill checkpointing in gdp.py (gdp-ckpt).

Usage:
  CPU-only (safe while GPU is busy):
    python3 test_gdp_ckpt.py --cpu-check
  Full GPU test (exactness vs 2-step split + prefix-cache hit + mixed batch + timing):
    python3 test_gdp_ckpt.py
"""

import argparse
from types import SimpleNamespace

import torch

from vllm.models.mistral.mistral_large5.nvidia.gdp import (
    gdp_prefill_checkpoint_alignment,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.v1.kv_cache_interface import (
    get_reusable_prefix_length,
    is_mamba_prefill_checkpoint_valid,
)


def run_cpu_check() -> None:
    print("=== [CPU-CHECK 1/2] gdp_prefill_checkpoint_alignment ===")
    cfg_on = SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=True))
    cfg_off = SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False))
    assert gdp_prefill_checkpoint_alignment(cfg_on, False) == FLA_CHUNK_SIZE
    assert gdp_prefill_checkpoint_alignment(cfg_on, True) == FLA_CHUNK_SIZE
    assert gdp_prefill_checkpoint_alignment(cfg_off, False) is None
    assert gdp_prefill_checkpoint_alignment(cfg_off, True) is None
    print(f"  OK returns {FLA_CHUNK_SIZE} for FLA & cuDNN when prefix caching is on, None when off.")

    print("\n=== [CPU-CHECK 2/2] Scheduler single-step eligibility (FP8=1408, BF16=768) ===")
    for name, block_size in (("FP8", 1408), ("BF16", 768)):
        for n in (1491, 2086, 3289, 7818):
            ckpt = get_reusable_prefix_length(n, num_hash_lookahead_tokens=1, alignment_tokens=block_size)
            ok = is_mamba_prefill_checkpoint_valid(
                query_start=0,
                query_end=n,
                checkpoint_position=ckpt,
                hash_block_size=block_size,
                checkpoint_alignment=FLA_CHUNK_SIZE,
            )
            assert ok, f"{name} N={n} ckpt={ckpt} should run in 1 step"
        # N=8962 step 2 after first chunk of 5*1408=7040 (or 10*768=7680):
        step1 = (8192 // block_size) * block_size
        n = 8962
        ckpt = get_reusable_prefix_length(n, num_hash_lookahead_tokens=1, alignment_tokens=block_size)
        ok = is_mamba_prefill_checkpoint_valid(
            query_start=step1,
            query_end=n,
            checkpoint_position=ckpt,
            hash_block_size=block_size,
            checkpoint_alignment=FLA_CHUNK_SIZE,
        )
        assert ok, f"{name} N={n} step2 [{step1}..{n}] ckpt={ckpt} should not split into step 3"
        print(f"  OK {name} (block={block_size}): N=1491..7818 run in 1 step; N=8962 runs in 2 steps (step1={step1}, ckpt={ckpt}).")

    print("\nALL CPU-CHECK OK")


def run_gpu_test() -> None:
    import time
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointExporter,
        MambaPrefillCheckpointMetadata,
    )
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.models.mistral.mistral_large5.nvidia.gdp import (
        gated_delta_net_prefill,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    device = torch.device("cuda")
    torch.manual_seed(42)

    # Exact NemoChonk-Nano-95B GDP dimensions
    H = 24
    K = 128
    V = 64
    NH = 3
    CONV_K = 4
    STATE_LEN = CONV_K - 1
    Q_DIM = H * K
    K_DIM = H * NH * K
    V_DIM = H * NH * V
    CONV_DIM = Q_DIM + K_DIM + V_DIM

    conv_weight = torch.randn(CONV_DIM, CONV_K, dtype=torch.bfloat16, device=device) * 0.1
    exporter = MambaPrefillCheckpointExporter(state_len=STATE_LEN)

    def split_qkv(mixed):
        t = mixed.shape[0]
        q, k, v = mixed.split([Q_DIM, K_DIM, V_DIM], dim=-1)
        return q.view(t, H, K), k.view(t, H, NH, K), v.view(t, H, NH, V)

    def make_inputs(n_tok):
        raw = torch.randn(n_tok, CONV_DIM, dtype=torch.bfloat16, device=device) * 0.25
        g = -torch.rand(n_tok, H, dtype=torch.float32, device=device) * 0.5 - 0.05
        beta = torch.rand(n_tok, H, NH, dtype=torch.float32, device=device) * 0.5 + 0.1
        return raw, g, beta

    def run_single_seq_test(label: str, n_tok: int, ckpt_pos: int, has_init: bool):
        raw, g, beta = make_inputs(n_tok)
        init_conv = (
            torch.randn(CONV_DIM, STATE_LEN, dtype=torch.bfloat16, device=device) * 0.2
            if has_init
            else torch.zeros(CONV_DIM, STATE_LEN, dtype=torch.bfloat16, device=device)
        )
        init_ssm = (
            torch.randn(H, V, K, dtype=torch.float32, device=device) * 0.1
            if has_init
            else torch.zeros(H, V, K, dtype=torch.float32, device=device)
        )

        # ---- Reference: 2-step split at ckpt_pos (what -r5 does today) ----
        conv_pool_ref = torch.zeros(4, CONV_DIM, STATE_LEN, dtype=torch.bfloat16, device=device)
        ssm_pool_ref = torch.zeros(4, H, V, K, dtype=torch.float32, device=device)
        conv_pool_ref[1].copy_(init_conv)
        ssm_pool_ref[1].copy_(init_ssm)

        # Step 1: [0, ckpt_pos)
        cu1 = torch.tensor([0, ckpt_pos], dtype=torch.int32, device=device)
        m1 = causal_conv1d_fn(
            raw[:ckpt_pos].transpose(0, 1),
            conv_weight,
            None,
            activation="silu",
            conv_states=conv_pool_ref,
            has_initial_state=torch.tensor([has_init], dtype=torch.bool, device=device),
            cache_indices=torch.tensor([1], dtype=torch.int32, device=device),
            query_start_loc=cu1,
        ).transpose(0, 1)
        q1, k1, v1 = split_qkv(m1)
        out1, st1 = gated_delta_net_prefill(
            q1, k1, v1, g[:ckpt_pos], beta[:ckpt_pos], ssm_pool_ref[1:2].clone(), cu1
        )
        ref_ckpt_conv = conv_pool_ref[1].clone()
        ref_ckpt_ssm = st1[0].clone()

        # Step 2: [ckpt_pos, n_tok) resuming from checkpoint state
        conv_pool_ref[2].copy_(ref_ckpt_conv)
        ssm_pool_ref[2].copy_(ref_ckpt_ssm)
        cu2 = torch.tensor([0, n_tok - ckpt_pos], dtype=torch.int32, device=device)
        m2 = causal_conv1d_fn(
            raw[ckpt_pos:].transpose(0, 1),
            conv_weight,
            None,
            activation="silu",
            conv_states=conv_pool_ref,
            has_initial_state=torch.tensor([True], dtype=torch.bool, device=device),
            cache_indices=torch.tensor([2], dtype=torch.int32, device=device),
            query_start_loc=cu2,
        ).transpose(0, 1)
        q2, k2, v2 = split_qkv(m2)
        out2, st2 = gated_delta_net_prefill(
            q2, k2, v2, g[ckpt_pos:], beta[ckpt_pos:], ssm_pool_ref[2:3].clone(), cu2
        )
        ref_out = torch.cat([out1, out2], dim=0)
        ref_final_conv = conv_pool_ref[2].clone()
        ref_final_ssm = st2[0].clone()

        # ---- Single-step checkpointed path (gdp-ckpt) ----
        conv_pool = torch.zeros(4, CONV_DIM, STATE_LEN, dtype=torch.bfloat16, device=device)
        ssm_pool = torch.zeros(4, H, V, K, dtype=torch.float32, device=device)
        conv_pool[2].copy_(init_conv)
        ssm_pool[2].copy_(init_ssm)

        cu = torch.tensor([0, n_tok], dtype=torch.int32, device=device)
        mixed = causal_conv1d_fn(
            raw.transpose(0, 1),
            conv_weight,
            None,
            activation="silu",
            conv_states=conv_pool,
            has_initial_state=torch.tensor([has_init], dtype=torch.bool, device=device),
            cache_indices=torch.tensor([2], dtype=torch.int32, device=device),
            query_start_loc=cu,
        ).transpose(0, 1)
        q, k, v = split_qkv(mixed)
        ckpt_meta = MambaPrefillCheckpointMetadata(
            checkpoint_offsets=torch.tensor([ckpt_pos], dtype=torch.int32, device=device),
            state_indices=torch.tensor([1], dtype=torch.int32, device=device),
            offsets=[ckpt_pos],
            query_lens=[n_tok],
        )
        ckpt_buf = ssm_pool.new_empty((1, H, V, K))
        out_one, st_one = gated_delta_net_prefill(
            q,
            k,
            v,
            g,
            beta,
            ssm_pool[2:3].clone(),
            cu,
            checkpoint_state=ckpt_buf,
            checkpoint_offsets=ckpt_meta.checkpoint_offsets,
        )
        ssm_pool[2] = st_one[0]
        exporter.export(
            ckpt_meta,
            raw_qkv=raw,
            conv_state=conv_pool,
            cu_seqlens=cu,
            recurrent_checkpoint=ckpt_buf,
            recurrent_state=ssm_pool,
        )

        conv_ckpt_diff = (conv_pool[1] - ref_ckpt_conv).abs().max().item()
        ssm_ckpt_diff = (ssm_pool[1] - ref_ckpt_ssm).abs().max().item()
        conv_final_diff = (conv_pool[2] - ref_final_conv).abs().max().item()
        ssm_final_diff = (ssm_pool[2] - ref_final_ssm).abs().max().item()
        out_diff = (out_one - ref_out).abs().max().item()

        # ---- Simulate subsequent request hitting the exported checkpoint ----
        conv_hit = torch.zeros(4, CONV_DIM, STATE_LEN, dtype=torch.bfloat16, device=device)
        ssm_hit = torch.zeros(4, H, V, K, dtype=torch.float32, device=device)
        conv_hit[3].copy_(conv_pool[1])
        ssm_hit[3].copy_(ssm_pool[1])
        m_hit = causal_conv1d_fn(
            raw[ckpt_pos:].transpose(0, 1),
            conv_weight,
            None,
            activation="silu",
            conv_states=conv_hit,
            has_initial_state=torch.tensor([True], dtype=torch.bool, device=device),
            cache_indices=torch.tensor([3], dtype=torch.int32, device=device),
            query_start_loc=cu2,
        ).transpose(0, 1)
        qh, kh, vh = split_qkv(m_hit)
        out_hit, st_hit = gated_delta_net_prefill(
            qh, kh, vh, g[ckpt_pos:], beta[ckpt_pos:], ssm_hit[3:4].clone(), cu2
        )
        hit_out_diff = (out_hit - out2).abs().max().item()
        hit_ssm_diff = (st_hit[0] - ref_final_ssm).abs().max().item()

        print(
            f"  {label:32s} conv_ckpt={conv_ckpt_diff:.2e} ssm_ckpt={ssm_ckpt_diff:.2e} "
            f"out={out_diff:.2e} final_ssm={ssm_final_diff:.2e} hit_out={hit_out_diff:.2e} hit_ssm={hit_ssm_diff:.2e}"
        )
        assert conv_ckpt_diff == 0.0, f"conv checkpoint mismatch: {conv_ckpt_diff}"
        assert conv_final_diff == 0.0, f"conv final mismatch: {conv_final_diff}"
        assert ssm_ckpt_diff < 1e-4, f"ssm checkpoint mismatch: {ssm_ckpt_diff}"
        assert ssm_final_diff < 1e-4, f"ssm final mismatch: {ssm_final_diff}"
        assert out_diff < 1e-2, f"output mismatch: {out_diff}"
        assert hit_out_diff < 1e-3, f"prefix-cache hit output mismatch: {hit_out_diff}"
        assert hit_ssm_diff < 1e-4, f"prefix-cache hit final ssm mismatch: {hit_ssm_diff}"

    print("\n=== [GPU 1/3] Single-sequence exactness vs 2-step split & prefix-cache hit ===")
    run_single_seq_test("FP8 cold N=2086 ckpt=1408", 2086, 1408, has_init=False)
    run_single_seq_test("FP8 cold N=1491 ckpt=1408", 1491, 1408, has_init=False)
    run_single_seq_test("BF16 cold N=2086 ckpt=1536", 2086, 1536, has_init=False)
    run_single_seq_test("FP8 cont N=1922 ckpt=1408", 1922, 1408, has_init=True)

    print("\n=== [GPU 2/3] Mixed batch (1 decode + 1 ckpt prefill + 1 plain prefill + 1 zero-pad) ===")
    # Row 0: decode (1 tok, no ckpt)
    # Row 1: prefill (2086 tok, ckpt=1408 -> slot 5)
    # Row 2: prefill (300 tok, no ckpt)
    # Row 3: zero-len padding (0 tok, no ckpt)
    raw_d, _, _ = make_inputs(1)
    raw_p1, g_p1, b_p1 = make_inputs(2086)
    raw_p2, g_p2, b_p2 = make_inputs(300)
    raw_all = torch.cat([raw_d, raw_p1, raw_p2], dim=0)
    non_spec_cu = torch.tensor([0, 1, 2087, 2387, 2387], dtype=torch.int32, device=device)
    prefill_cu = non_spec_cu[1:] - 1  # [0, 2086, 2386, 2386]

    conv_pool = torch.zeros(10, CONV_DIM, STATE_LEN, dtype=torch.bfloat16, device=device)
    ssm_pool = torch.zeros(10, H, V, K, dtype=torch.float32, device=device)
    sentinel_conv = torch.full((CONV_DIM, STATE_LEN), 7.5, dtype=torch.bfloat16, device=device)
    sentinel_ssm = torch.full((H, V, K), 7.5, dtype=torch.float32, device=device)
    conv_pool[0].copy_(sentinel_conv)
    ssm_pool[0].copy_(sentinel_ssm)

    mixed_all = causal_conv1d_fn(
        raw_all.transpose(0, 1),
        conv_weight,
        None,
        activation="silu",
        conv_states=conv_pool,
        has_initial_state=torch.tensor([False, False, False, False], dtype=torch.bool, device=device),
        cache_indices=torch.tensor([1, 2, 3, NULL_BLOCK_ID], dtype=torch.int32, device=device),
        query_start_loc=non_spec_cu,
    ).transpose(0, 1)
    qp, kp, vp = split_qkv(mixed_all[1:])
    gp = torch.cat([g_p1, g_p2], dim=0)
    bp = torch.cat([b_p1, b_p2], dim=0)
    ckpt_meta = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor([0, 1408, 0, 0], dtype=torch.int32, device=device),
        state_indices=torch.tensor([NULL_BLOCK_ID, 5, NULL_BLOCK_ID, NULL_BLOCK_ID], dtype=torch.int32, device=device),
        offsets=[0, 1408, 0, 0],
        query_lens=[1, 2086, 300, 0],
    )
    init_p = torch.zeros(3, H, V, K, dtype=torch.float32, device=device)
    ckpt_buf = ssm_pool.new_empty((4, H, V, K))
    first = 4 - init_p.shape[0]
    assert first == 1
    out_p, st_p = gated_delta_net_prefill(
        qp,
        kp,
        vp,
        gp,
        bp,
        init_p,
        prefill_cu,
        checkpoint_state=ckpt_buf[first:],
        checkpoint_offsets=ckpt_meta.checkpoint_offsets[first:],
    )
    exporter.export(
        ckpt_meta,
        raw_qkv=raw_all,
        conv_state=conv_pool,
        cu_seqlens=non_spec_cu,
        recurrent_checkpoint=ckpt_buf,
        recurrent_state=ssm_pool,
    )
    # Reference for Row 1's checkpoint at 1408
    conv_ref = torch.zeros(2, CONV_DIM, STATE_LEN, dtype=torch.bfloat16, device=device)
    m_ref = causal_conv1d_fn(
        raw_p1[:1408].transpose(0, 1),
        conv_weight,
        None,
        activation="silu",
        conv_states=conv_ref,
        has_initial_state=torch.tensor([False], dtype=torch.bool, device=device),
        cache_indices=torch.tensor([1], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 1408], dtype=torch.int32, device=device),
    ).transpose(0, 1)
    qr, kr, vr = split_qkv(m_ref)
    _, st_r = gated_delta_net_prefill(
        qr, kr, vr, g_p1[:1408], b_p1[:1408],
        torch.zeros(1, H, V, K, dtype=torch.float32, device=device),
        torch.tensor([0, 1408], dtype=torch.int32, device=device),
    )
    assert (conv_pool[5] - conv_ref[1]).abs().max().item() == 0.0
    assert (ssm_pool[5] - st_r[0]).abs().max().item() < 1e-4
    # Slot 0 (NULL_BLOCK_ID) must NOT be clobbered by exporter!
    assert (conv_pool[0] - sentinel_conv).abs().max().item() == 0.0
    assert (ssm_pool[0] - sentinel_ssm).abs().max().item() == 0.0
    print("  OK mixed batch (decode + ckpt prefill + plain prefill + zero-pad) exact & NULL_BLOCK untouched!")

    print("\n=== [GPU 3/3] Microbenchmark: 1-step 2086 (with ckpt) vs 2-step 1408+678 (32 layers) ===")
    raw, g, beta = make_inputs(2086)
    q, k, v = split_qkv(raw)
    init = torch.zeros(1, H, V, K, dtype=torch.float32, device=device)
    cu_full = torch.tensor([0, 2086], dtype=torch.int32, device=device)
    cu_a = torch.tensor([0, 1408], dtype=torch.int32, device=device)
    cu_b = torch.tensor([0, 678], dtype=torch.int32, device=device)
    ckpt_buf = torch.empty_like(init)
    ckpt_off = torch.tensor([1408], dtype=torch.int32, device=device)
    # Warmup
    for _ in range(3):
        gated_delta_net_prefill(q, k, v, g, beta, init, cu_full, ckpt_buf, ckpt_off)
        gated_delta_net_prefill(q[:1408], k[:1408], v[:1408], g[:1408], beta[:1408], init, cu_a)
        gated_delta_net_prefill(q[1408:], k[1408:], v[1408:], g[1408:], beta[1408:], init, cu_b)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(32):
        gated_delta_net_prefill(q, k, v, g, beta, init, cu_full, ckpt_buf, ckpt_off)
    ev1.record()
    torch.cuda.synchronize()
    t_1step = ev0.elapsed_time(ev1)

    ev0.record()
    for _ in range(32):
        gated_delta_net_prefill(q[:1408], k[:1408], v[:1408], g[:1408], beta[:1408], init, cu_a)
        gated_delta_net_prefill(q[1408:], k[1408:], v[1408:], g[1408:], beta[1408:], init, cu_b)
    ev1.record()
    torch.cuda.synchronize()
    t_2step = ev0.elapsed_time(ev1)
    print(f"  32x GDP FLA prefill: 1-step(2086+ckpt) = {t_1step:.2f} ms vs 2-step(1408+678) = {t_2step:.2f} ms")
    print("\nALL GPU TESTS OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu-check", action="store_true")
    args = p.parse_args()
    run_cpu_check()
    if not args.cpu_check:
        run_gpu_test()
