# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts split into a GPU bank and a host bank (expert_banks.py), and
the routed-expert counts that rank them (route_counts.py).

The CPU cases check placement, the split and the counting by value. The CUDA
cases hold the two-bank MoE to the one-bank Marlin kernel on the same MXFP4
weights (DeepSeek-V4.1-Flash's expert shapes at TP4): eagerly, with the host
bank staged into GPU memory, and replayed from a CUDA graph.
"""

import json

import pytest
import torch

from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe import expert_banks
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.expert_banks import (
    BankLayout,
    ExpertBanks,
    empty_pinned,
    fused_moe_banks,
    load_route_counts,
    select_host_experts,
    split_expert_banks,
    uniform_host_experts,
)
from vllm.model_executor.layers.fused_moe.route_counts import (
    ROUTE_COUNTS_FORMAT,
    RouteCounter,
)
from vllm.platforms import current_platform

_HAS_MARLIN_CUDA = (
    current_platform.is_cuda() and current_platform.has_device_capability((8, 0))
)


def test_select_host_experts_takes_globally_least_routed():
    counts = {
        0: [5, 1, 9, 0],
        1: [2, 7, 3, 8],
        2: [4, 6, 1, 1],
    }
    # Ascending: (0,3)=0, (0,1)=1, (2,2)=1, (2,3)=1, (1,0)=2, (1,2)=3, ...
    assert select_host_experts(counts, num_host=4, min_gpu=1) == {
        0: [1, 3],
        2: [2, 3],
    }
    # A layer never drops below min_gpu experts on the GPU; the budget moves on
    # to the next-least-routed pair of another layer.
    assert select_host_experts(counts, num_host=4, min_gpu=3) == {
        0: [3],
        1: [0],
        2: [2],
    }
    assert select_host_experts(counts, num_host=100, min_gpu=3) == {
        0: [3],
        1: [0],
        2: [2],
    }
    assert select_host_experts(counts, num_host=0, min_gpu=1) == {}


def test_select_host_experts_breaks_ties_by_layer_then_expert():
    counts = {1: [0, 0, 0, 0], 0: [0, 0, 0, 0]}
    assert select_host_experts(counts, num_host=5, min_gpu=1) == {
        0: [0, 1, 2],
        1: [0, 1],
    }


def test_uniform_host_experts_spreads_over_layers():
    # 7 over 3 layers: 3, 2, 2, the highest expert ids.
    assert uniform_host_experts([4, 2, 3], 8, 7, min_gpu=2) == {
        2: [5, 6, 7],
        3: [6, 7],
        4: [6, 7],
    }
    # min_gpu caps every layer.
    assert uniform_host_experts([0, 1], 8, 100, min_gpu=5) == {
        0: [5, 6, 7],
        1: [5, 6, 7],
    }
    assert uniform_host_experts([], 8, 4, min_gpu=1) == {}


def _counts_file(layers, decode=None):
    return {
        "format": ROUTE_COUNTS_FORMAT,
        "num_experts": max(len(r) for r in layers.values()),
        "top_k": 2,
        "layers": layers,
        "decode_layers": decode or {k: [0] * len(v) for k, v in layers.items()},
    }


def test_rankings_are_validated(tmp_path):
    from vllm.model_executor.layers.fused_moe.expert_banks import (
        check_route_counts,
    )

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"layers": {"0": [1, 2]}}))
    with pytest.raises(ValueError, match="not a routed-expert counts file"):
        load_route_counts(str(bad))
    counts = {0: [1, 2, 3, 4], 1: [1, 2, 3]}
    with pytest.raises(ValueError, match="no counts for MoE layers \\[2\\]"):
        check_route_counts(counts, (0, 1, 2), 4, "f")
    with pytest.raises(ValueError, match="counts \\{1: 3\\} experts"):
        check_route_counts(counts, (0, 1), 4, "f")
    assert check_route_counts({0: [1, 2], 5: [0]}, (0,), 2, "f") == {0: [1, 2]}


def test_zero_ties_spread_over_layers():
    counts = {0: [0, 0, 0, 5], 1: [0, 0, 0, 5], 2: [0, 0, 0, 5]}
    # Six of nine never-routed pairs: two from every layer, not 0's and 1's.
    assert select_host_experts(counts, num_host=6, min_gpu=1) == {
        0: [0, 1],
        1: [0, 1],
        2: [0, 1],
    }


def test_offload_beyond_min_gpu_is_an_error(monkeypatch, tmp_path):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.offload import OffloadConfig, UVAOffloadConfig

    monkeypatch.setattr(expert_banks, "moe_layer_indices", lambda: (0,))
    expert_banks._host_expert_plan.cache_clear()
    config = VllmConfig(
        offload_config=OffloadConfig(
            uva=UVAOffloadConfig(moe_expert_offload_gb=4 / 1024, moe_expert_min_gpu=2)
        )
    )
    with (
        set_current_vllm_config(config),
        pytest.raises(ValueError, match="leaves room for 2"),
    ):
        expert_banks.plan_host_experts(0, 4, 1 << 20)
    expert_banks._host_expert_plan.cache_clear()


def test_rank_by_decode_counts(monkeypatch, tmp_path):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.offload import OffloadConfig, UVAOffloadConfig

    rankings = tmp_path / "counts.json"
    # Expert 0 is cold overall but hot in decode steps.
    rankings.write_text(json.dumps(_counts_file(
        {"0": [1, 50, 60, 70]}, decode={"0": [40, 2, 3, 4]}
    )))  # fmt: skip
    monkeypatch.setattr(expert_banks, "moe_layer_indices", lambda: (0,))
    for stage, rank_decode, expected in (
        (0, None, [0]),
        (64, None, [1]),
        (0, True, [1]),
        (64, False, [0]),
    ):
        expert_banks._host_expert_plan.cache_clear()
        config = VllmConfig(offload_config=OffloadConfig(uva=UVAOffloadConfig(
            moe_expert_rankings=str(rankings), moe_expert_offload_gb=1 / 1024,
            moe_expert_min_gpu=1, moe_expert_stage_tokens=stage,
            moe_expert_rank_decode=rank_decode)))  # fmt: skip
        with set_current_vllm_config(config):
            assert expert_banks.plan_host_experts(0, 4, 1 << 20) == expected
    expert_banks._host_expert_plan.cache_clear()


def test_plan_host_experts_skips_draft_layers(monkeypatch, tmp_path):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.offload import OffloadConfig, UVAOffloadConfig

    rankings = tmp_path / "counts.json"
    # Layer 3 is a draft layer: its (zero) counts must not attract the budget.
    rankings.write_text(json.dumps(_counts_file(
        {"0": [9, 1, 8, 7], "1": [6, 5, 2, 9], "3": [0, 0]}
    )))  # fmt: skip
    monkeypatch.setattr(expert_banks, "moe_layer_indices", lambda: (0, 1))
    expert_banks._host_expert_plan.cache_clear()
    expert_bytes = 1 << 20
    config = VllmConfig(
        offload_config=OffloadConfig(
            uva=UVAOffloadConfig(
                moe_expert_rankings=str(rankings),
                moe_expert_offload_gb=3 / 1024,  # three experts of 1 MiB
                moe_expert_min_gpu=1,
            )
        )
    )
    with set_current_vllm_config(config):
        plan = {
            layer: expert_banks.plan_host_experts(layer, 4, expert_bytes)
            for layer in (0, 1, 3)
        }
    assert plan == {0: [1], 1: [1, 2], 3: []}

    # Without rankings: a uniform slice by expert id.
    config.offload_config.uva.moe_expert_rankings = None
    expert_banks._host_expert_plan.cache_clear()
    with set_current_vllm_config(config):
        plan = {
            layer: expert_banks.plan_host_experts(layer, 4, expert_bytes)
            for layer in (0, 1, 3)
        }
    assert plan == {0: [2, 3], 1: [3], 3: []}
    expert_banks._host_expert_plan.cache_clear()


def test_bank_layout_indices():
    layout = BankLayout([1, 4, 5], 7)
    assert layout.num_gpu == 4 and layout.num_host == 3
    assert layout.gpu_index == [0, -1, 1, 2, -1, -1, 3]
    assert layout.host_index == [-1, 0, -1, -1, 1, 2, -1]
    assert layout.gpu_experts == [0, 2, 3, 6]


def test_route_counts_file_round_trip(tmp_path):
    # Layer 9 stands for a draft layer with fewer experts.
    counter = RouteCounter(
        {0: 4, 2: 4, 9: 2},
        top_k=2,
        device=torch.device("cpu"),
        path=str(tmp_path / "counts.json"),
    )
    counter.begin_step(decode_only=False)
    counter.sink(0).record(torch.tensor([[0, 1], [1, 3]]))
    counter.sink(2).record(torch.tensor([[2, 3], [2, 0]]))
    counter.sink(9).record(torch.tensor([[1, 0], [1, 0]]))
    counter.begin_step(decode_only=True)
    counter.sink(0).record(torch.tensor([[3, 1]]))
    counter.sink(2).record(torch.tensor([[2, 1]]))
    counter.sink(9).record(torch.tensor([[0, 1]]))
    counter.write()

    with open(tmp_path / "counts.json") as f:
        data = json.load(f)
    assert data["format"] == ROUTE_COUNTS_FORMAT
    assert data["num_experts"] == 4 and data["top_k"] == 2
    assert data["layers"] == {"0": [1, 3, 0, 2], "2": [1, 1, 3, 1], "9": [3, 3]}
    assert data["decode_layers"] == {"0": [0, 1, 0, 1], "2": [0, 1, 1, 0], "9": [1, 1]}
    assert data["num_tokens"] == 3 and data["decode_num_tokens"] == 1
    assert load_route_counts(str(tmp_path / "counts.json")) == {
        0: [1, 3, 0, 2],
        2: [1, 1, 3, 1],
        9: [3, 3],
    }


def test_route_counts_skip_padding_rows():
    counter = RouteCounter({0: 4}, top_k=2, device=torch.device("cpu"), write=False)
    counter.begin_step(decode_only=False)
    # Two real tokens, a padded row the router left routed, and one it masked.
    topk_ids = torch.tensor([[0, 1], [1, 2], [3, 3], [-1, -1]])
    is_padding = torch.tensor([False, False, True, True])
    ctx = ForwardContext(
        no_compile_layers={}, attn_metadata={}, slot_mapping={}, is_padding=is_padding
    )
    with override_forward_context(ctx):
        counter.sink(0).record(topk_ids)
    assert counter.counts[0, 0].tolist() == [1, 2, 1, 0]
    assert counter.counts[0, 1].tolist() == [0, 0, 0, 0]


def test_route_counts_drop_warmup_and_dummy_steps():
    counter = RouteCounter({0: 2}, top_k=1, device=torch.device("cpu"), write=False)
    counter.sink(0).record(torch.tensor([[1], [1]]))  # profiling / capture
    counter.begin_step(decode_only=True)
    counter.sink(0).record(torch.tensor([[0]]))
    counter.discard_step()  # a dummy forward while serving
    counter.sink(0).record(torch.tensor([[1]]))
    counter.begin_step(decode_only=False)
    counter.sink(0).record(torch.tensor([[1]]))
    data = counter.to_json()
    assert data["layers"] == {"0": [1, 1]} and data["decode_layers"] == {"0": [1, 0]}


def test_route_counts_continue_from_existing_file(tmp_path):
    path = tmp_path / "counts.json"
    first = RouteCounter({0: 2, 3: 1}, top_k=1, device=torch.device("cpu"),
                         path=str(path))  # fmt: skip
    first.begin_step(decode_only=True)
    first.sink(0).record(torch.tensor([[1]]))
    first.begin_step(decode_only=False)
    first.sink(0).record(torch.tensor([[0], [1]]))
    first.write()
    second = RouteCounter({0: 2, 3: 1}, top_k=1, device=torch.device("cpu"),
                          path=str(path))  # fmt: skip
    second.begin_step(decode_only=True)
    second.sink(0).record(torch.tensor([[0]]))
    second.write()
    with open(path) as f:
        data = json.load(f)
    assert data["layers"]["0"] == [2, 2] and data["decode_layers"]["0"] == [1, 1]
    # Another model's file is not overwritten.
    with pytest.raises(ValueError, match="not written for this model"):
        RouteCounter({0: 4}, top_k=1, device=torch.device("cpu"), path=str(path))


def test_route_counts_write_errors_do_not_raise(tmp_path):
    counter = RouteCounter({0: 2}, top_k=1, device=torch.device("cpu"),
                           path=str(tmp_path / "missing" / "counts.json"))  # fmt: skip
    counter.begin_step(decode_only=False)
    counter.write()
    counter.write()


def test_split_expert_banks_partitions_experts():
    # One TP4 rank of DeepSeek-V4.1-Flash in Marlin MXFP4 layout, 16 experts.
    num_experts, hidden, shard = 16, 5120, 576
    gen = torch.Generator().manual_seed(0)
    tensors = {
        "w13": torch.randint(
            0,
            255,
            (num_experts, hidden // 16, 2 * shard * 2),
            dtype=torch.uint8,
            generator=gen,
        ),
        "w2": torch.randint(
            0,
            255,
            (num_experts, shard // 16, hidden * 2),
            dtype=torch.uint8,
            generator=gen,
        ),
        "w13_scale": torch.randint(
            0,
            255,
            (num_experts, hidden // 32, 2 * shard),
            dtype=torch.uint8,
            generator=gen,
        ),
        "w2_scale": torch.randint(
            0,
            255,
            (num_experts, shard // 32, hidden),
            dtype=torch.uint8,
            generator=gen,
        ),
    }
    host_experts = [1, 4, 5, 15]
    gpu, host = split_expert_banks(tensors, host_experts)

    assert gpu.num_experts == 12 and host.num_experts == 4
    assert gpu.host is None and host.host is not None
    for bank, size in ((gpu, 12), (host, 4)):
        for name, t in tensors.items():
            assert bank[name].shape == (size, *t.shape[1:])
        assert bank.expert_map.dtype == torch.int32
    for expert in range(num_experts):
        in_gpu, in_host = int(gpu.expert_map[expert]), int(host.expert_map[expert])
        assert (in_gpu >= 0) != (in_host >= 0)
        bank, index = (host, in_host) if expert in host_experts else (gpu, in_gpu)
        for name, t in tensors.items():
            assert torch.equal(bank[name][index], t[expert])
    assert host.expert_map[host_experts].tolist() == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# CUDA


@pytest.mark.skipif(not _HAS_MARLIN_CUDA, reason="needs CUDA sm80+")
def test_empty_pinned_is_exact_and_device_readable():
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    # 0.75 GiB + 1 KiB: the caching host allocator would lock 1 GiB.
    shape = (3 * (1 << 28) + 1024,)
    t = empty_pinned(shape, torch.uint8)
    assert t.untyped_storage().nbytes() == shape[0]
    assert t.is_pinned()
    t[:4096].fill_(7)
    t[-4096:].fill_(9)
    view = get_accelerator_view_from_cpu_tensor(t)
    assert view.is_cuda
    assert int(view[:4096].sum()) == 7 * 4096
    assert int(view[-4096:].sum()) == 9 * 4096
    del view, t


def _random_mxfp4_marlin_layer(num_experts, hidden, inter, device):
    """Random MXFP4 experts (every byte is two valid E2M1 values; E8M0 scales
    near 1) in Marlin's layout, via the loader's own conversion."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        prepare_moe_mxfp4_layer_for_marlin,
    )

    gen = torch.Generator(device="cpu").manual_seed(0)

    def rand(*shape, lo=0, hi=256):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, generator=gen).to(device)

    w13 = rand(num_experts, 2 * inter, hidden // 2)
    w2 = rand(num_experts, hidden, inter // 2)
    s13 = rand(num_experts, 2 * inter, hidden // 32, lo=118, hi=123)
    s2 = rand(num_experts, hidden, inter // 32, lo=118, hi=123)
    layer = SimpleNamespace(params_dtype=torch.bfloat16)
    w13, w2, s13, s2, _, _ = prepare_moe_mxfp4_layer_for_marlin(
        layer, w13, w2, s13, s2, None, None
    )
    return {"w13": w13, "w2": w2, "w13_scale": s13, "w2_scale": s2}


def _activation(act, output, input, topk_ids=None, expert_map=None):
    apply_moe_activation(act, output, input)


def _one_bank(x, tensors, topk_weights, topk_ids, num_experts):
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        fused_marlin_moe,
    )
    from vllm.scalar_type import scalar_types

    return fused_marlin_moe(
        x,
        tensors["w13"],
        tensors["w2"],
        None,
        None,
        tensors["w13_scale"],
        tensors["w2_scale"],
        topk_weights,
        topk_ids,
        quant_type_id=scalar_types.float4_e2m1f.id,
        global_num_experts=num_experts,
    )


def _two_banks(x, banks, topk_weights, topk_ids, num_experts):
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        MarlinBankGemm,
    )
    from vllm.scalar_type import scalar_types

    M, K = x.shape
    topk = topk_ids.shape[1]
    gemm = MarlinBankGemm(scalar_types.float4_e2m1f.id, x.device)
    inter = gemm.intermediate_size(banks[0])
    cache13 = torch.empty(M * topk * max(2 * inter, K), dtype=x.dtype, device=x.device)
    cache2 = torch.empty(M * topk * max(inter, K), dtype=x.dtype, device=x.device)
    out = fused_moe_banks(
        x,
        banks,
        gemm,
        topk_weights,
        topk_ids,
        num_experts,
        MoEActivation.SILU,
        _activation,
        cache13,
        cache2,
    )
    return out.view(M, topk, K).sum(dim=1)


def _routing(num_tokens, num_experts, topk, gen, device, prefer=None):
    scores = torch.rand(num_tokens, num_experts, generator=gen)
    if prefer is not None:
        scores[:, prefer] += 10  # route every token to these experts
    topk_weights, topk_ids = scores.topk(topk, dim=1)
    topk_weights = (topk_weights / topk_weights.sum(1, keepdim=True)).float()
    return topk_weights.to(device), topk_ids.to(torch.int32).to(device)


# DeepSeek-V4.1-Flash per TP4 rank: hidden 5120, intermediate 2304 / 4, top-6.
_E, _K, _N, _TOPK = 48, 5120, 576, 6


@pytest.mark.skipif(not _HAS_MARLIN_CUDA, reason="needs CUDA sm80+")
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 64, 1000])
@pytest.mark.parametrize("stage", [False, True])
def test_two_banks_match_one_bank(num_tokens, stage):
    device = torch.device("cuda")
    tensors = _random_mxfp4_marlin_layer(_E, _K, _N, device)
    gen = torch.Generator().manual_seed(num_tokens)
    host_experts = sorted(torch.randperm(_E, generator=gen)[:12].tolist())
    gpu, host = split_expert_banks(tensors, host_experts)
    banks = ExpertBanks(gpu, host, stage_tokens=1 if stage else 0)
    assert host["w13"].is_cuda and host.host["w13"].is_pinned()

    x = (torch.randn(num_tokens, _K, generator=gen) / 4).to(torch.bfloat16).to(device)
    # Make sure the host bank gets tokens.
    topk_weights, topk_ids = _routing(
        num_tokens, _E, _TOPK, gen, device, prefer=host_experts[:2]
    )
    ref = _one_bank(x, tensors, topk_weights, topk_ids, _E)
    out = _two_banks(x, banks.banks_for(num_tokens), topk_weights, topk_ids, _E)
    torch.accelerator.synchronize()
    assert torch.isfinite(ref).all() and ref.abs().max() > 0
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not _HAS_MARLIN_CUDA, reason="needs CUDA sm80+")
def test_two_banks_in_cuda_graph():
    device = torch.device("cuda")
    M = 4
    tensors = _random_mxfp4_marlin_layer(_E, _K, _N, device)
    gen = torch.Generator().manual_seed(1)
    host_experts = list(range(0, _E, 5))
    gpu, host = split_expert_banks(tensors, host_experts)
    # Staging is on: it must not happen inside the capture.
    banks = ExpertBanks(gpu, host, stage_tokens=1)

    x = torch.zeros(M, _K, dtype=torch.bfloat16, device=device)
    topk_weights = torch.zeros(M, _TOPK, dtype=torch.float32, device=device)
    topk_ids = torch.zeros(M, _TOPK, dtype=torch.int32, device=device)
    out = torch.empty(M, _K, dtype=torch.bfloat16, device=device)

    def step():
        out.copy_(_two_banks(x, banks.banks_for(M), topk_weights, topk_ids, _E))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()  # warm up outside the capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()

    gpu_only = [e for e in range(_E) if e not in host_experts][:_TOPK]
    # Replays with routings that use the host bank, only the GPU bank, and both.
    for prefer in (host_experts[:3], gpu_only, None):
        w, ids = _routing(M, _E, _TOPK, gen, device, prefer=prefer)
        x.copy_((torch.randn(M, _K, generator=gen) / 4).to(torch.bfloat16))
        topk_weights.copy_(w)
        topk_ids.copy_(ids)
        graph.replay()
        ref = _one_bank(x, tensors, topk_weights, topk_ids, _E)
        torch.accelerator.synchronize()
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


def test_route_counts_suppressed_steps_are_dropped():
    counter = RouteCounter({0: 2}, top_k=1, device=torch.device("cpu"), write=False)
    counter.begin_step(decode_only=False)
    with counter.suppress():
        # Warmup steps look like serving steps to the runner.
        counter.begin_step(decode_only=False)
        counter.sink(0).record(torch.tensor([[1], [1]]))
    counter.begin_step(decode_only=False)
    counter.sink(0).record(torch.tensor([[0]]))
    assert counter.to_json()["layers"] == {"0": [1, 0]}


def test_host_staging_release_frees_memory_reachable_elsewhere():
    from vllm.model_executor.layers.fused_moe.expert_banks import HostStaging

    staging = HostStaging()
    staging.tensors["w13"] = torch.empty(1 << 20, dtype=torch.uint8)
    # A loader-style closure that outlives loading keeps a reference.
    kept = staging.get("w13")
    assert kept.untyped_storage().nbytes() == 1 << 20
    staging.release()
    assert kept.untyped_storage().nbytes() == 0
    with pytest.raises(RuntimeError, match="not supported"):
        staging.get("w13")
    with pytest.raises(RuntimeError, match="not supported"):
        staging.check_loading()


@pytest.mark.skipif(not _HAS_MARLIN_CUDA, reason="needs CUDA sm80+")
def test_route_counts_in_cuda_graph_follow_phase():
    counter = RouteCounter({0: 4}, top_k=2, device=torch.device("cuda"), write=False)
    ids = torch.zeros(3, 2, dtype=torch.int32, device="cuda")
    sink = counter.sink(0)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        sink.record(ids)  # warmup, discarded
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        sink.record(ids)
    ids.copy_(torch.tensor([[0, 1], [1, 2], [3, 3]]))
    counter.begin_step(decode_only=True)
    graph.replay()
    counter.discard_step()
    graph.replay()
    counter.begin_step(decode_only=False)
    graph.replay()
    data = counter.to_json()
    assert data["decode_layers"] == {"0": [1, 2, 1, 2]}
    assert data["layers"] == {"0": [2, 4, 2, 4]}


@pytest.mark.skipif(not _HAS_MARLIN_CUDA, reason="needs CUDA sm80+")
def test_empty_pinned_stays_registered_while_a_view_lives(monkeypatch):
    import gc

    calls = []
    cudart = torch.cuda.cudart()

    class Recording:
        def __getattr__(self, name):
            return getattr(cudart, name)

        def cudaHostUnregister(self, ptr):
            calls.append(ptr)
            return cudart.cudaHostUnregister(ptr)

    monkeypatch.setattr(torch.cuda, "cudart", lambda: Recording())
    base = empty_pinned((1 << 20,), torch.uint8)
    gc.collect()
    assert base.is_pinned() and not calls
    view = base[4096:]
    del base
    gc.collect()
    assert view.is_pinned() and not calls
    del view
    gc.collect()
    assert len(calls) == 1


@pytest.mark.skipif(not _HAS_MARLIN_CUDA, reason="needs CUDA sm80+")
@pytest.mark.parametrize("num_tokens", [1, 6, 48, 256])
def test_two_banks_384_experts_with_padding_rows(num_tokens):
    """DeepSeek-V4.1-Flash's full expert count (block sizes as served) with
    padded tokens (all routes -1): the real tokens match the one-bank kernel
    to FP32-summation-order rounding."""
    device = torch.device("cuda")
    num_experts = 384
    tensors = _random_mxfp4_marlin_layer(num_experts, _K, _N, device)
    gen = torch.Generator().manual_seed(num_tokens)
    host_experts = sorted(torch.randperm(num_experts, generator=gen)[:250].tolist())
    gpu, host = split_expert_banks(tensors, host_experts)
    x = (torch.randn(num_tokens, _K, generator=gen) / 4).to(torch.bfloat16).to(device)
    topk_weights, topk_ids = _routing(num_tokens, num_experts, _TOPK, gen, device)
    real = torch.ones(num_tokens, dtype=torch.bool)
    if num_tokens > 1:
        real[num_tokens // 2 :: 3] = False  # CUDA-graph / DP padding rows
    topk_ids[~real.to(device)] = -1
    ref = _one_bank(x, tensors, topk_weights, topk_ids, num_experts)
    out = _two_banks(x, (gpu, host), topk_weights, topk_ids, num_experts)
    torch.accelerator.synchronize()
    ref, out = ref[real.to(device)].float(), out[real.to(device)].float()
    assert (out - ref).norm() / ref.norm() < 2e-3


def test_uneven_ranks_keep_equal_gpu_bytes(monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.offload import OffloadConfig, UVAOffloadConfig

    monkeypatch.setattr(expert_banks, "moe_layer_indices", lambda: (0, 1))
    config = VllmConfig(offload_config=OffloadConfig(uva=UVAOffloadConfig(
        moe_expert_offload_gb=8 / 1024, moe_expert_min_gpu=1)))  # fmt: skip
    mib = 1 << 20
    gpu_bytes = []
    # Ranks with 5 and 4 blocks of 1 MiB per expert, mean 4.5 MiB.
    for size in (5 * mib, 4 * mib):
        expert_banks._host_expert_plan.cache_clear()
        with set_current_vllm_config(config):
            host = sum(
                len(expert_banks.plan_host_experts(layer, 8, size, 9 * mib // 2))
                for layer in (0, 1)
            )
        gpu_bytes.append((16 - host) * size)
    expert_banks._host_expert_plan.cache_clear()
    # 16 experts x 4.5 MiB = 72 MiB, minus 8 MiB: 64 MiB of experts on either.
    assert abs(gpu_bytes[0] - gpu_bytes[1]) <= 5 * mib
    assert abs(gpu_bytes[1] - 64 * mib) <= 5 * mib


def test_pending_host_memory_is_registered_hottest_first(monkeypatch):
    from vllm.model_executor.layers.fused_moe import expert_banks as eb

    touched = []
    real_touch = eb._touch
    a = eb.empty_pinned((3, 8), torch.uint8, row_heat=[1, 9, 0])
    b = eb.empty_pinned((2, 8), torch.uint8, row_heat=[5, 7])
    ids = {a.data_ptr(): "a", b.data_ptr(): "b"}

    def touch(t):
        base = t.untyped_storage().data_ptr()
        touched.append((ids.get(base), (t.data_ptr() - base) // 8))
        return real_touch(t)

    monkeypatch.setattr(eb, "_touch", touch)
    assert not a.is_pinned()
    eb.place_pending_host_memory()
    assert touched == [("a", 1), ("b", 1), ("b", 0), ("a", 0), ("a", 2)]
    assert a.is_pinned() and b.is_pinned() and not eb._pending


def test_balanced_split_equalizes_host_traffic(monkeypatch, tmp_path):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.offload import OffloadConfig, UVAOffloadConfig

    rankings = tmp_path / "counts.json"
    counts = [i * i for i in range(64)]  # skewed: low ids cold
    rankings.write_text(json.dumps(_counts_file({"0": counts, "1": counts})))
    monkeypatch.setattr(expert_banks, "moe_layer_indices", lambda: (0, 1))
    expert_banks._host_expert_plan.cache_clear()
    expert_banks._balanced_split.cache_clear()
    mib = 1 << 20
    config = VllmConfig(offload_config=OffloadConfig(uva=UVAOffloadConfig(
        moe_expert_rankings=str(rankings), moe_expert_offload_gb=40 * 9 / 2 / 1024,
        moe_expert_min_gpu=8)))  # fmt: skip
    with set_current_vllm_config(config):
        wide, narrow = (
            expert_banks.plan_host_experts_balanced(
                0, 64, 9 * mib // 2, 5 * mib, 4 * mib, 2, 4, is_wide
            )
            for is_wide in (True, False)
        )
    expert_banks._host_expert_plan.cache_clear()
    expert_banks._balanced_split.cache_clear()
    # Same host bytes as the average plan, fewer experts on the wide ranks,
    # and nearly the same host bytes read per token.
    assert len(wide) < len(narrow)
    traffic = [b * sum(counts[e] for e in s) for b, s in ((5, wide), (4, narrow))]
    assert abs(traffic[0] - traffic[1]) <= 0.1 * max(traffic)
    assert abs(2 * 5 * len(wide) + 2 * 4 * len(narrow) - 4 * 4.5 * 20) <= 5


def test_pending_host_memory_touched_from_the_given_node(monkeypatch):
    import os

    from vllm.model_executor.layers.fused_moe import expert_banks as eb

    nodes = sorted(
        int(d[4:]) for d in os.listdir("/sys/devices/system/node") if d[4:].isdigit()
    )
    node = nodes[0]
    seen = []
    real_touch = eb._touch

    def touch(t):
        seen.append(os.sched_getaffinity(0))
        return real_touch(t)

    before = os.sched_getaffinity(0)
    eb.empty_pinned((2, 8), torch.uint8, row_heat=[1, 2])
    monkeypatch.setattr(eb, "_touch", touch)
    eb.place_pending_host_memory(node=node)
    assert seen and all(s == eb._node_cpus(node) & s for s in seen)
    assert all(s <= eb._node_cpus(node) for s in seen)
    assert os.sched_getaffinity(0) == before
