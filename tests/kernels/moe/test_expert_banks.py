# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts split into a GPU bank and a host bank (expert_banks.py), and
the routed-expert counts that rank them (route_counts.py).

The CPU cases check placement, the split and the counting by value. The CUDA
cases hold the two-bank Marlin MoE to the one-bank kernel on the same
weights: eagerly, with the host bank staged into GPU memory, and replayed from
a CUDA graph.
"""

import json

import pytest
import torch

from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.expert_banks import (
    ExpertBanks,
    load_route_counts,
    select_host_experts,
    split_expert_banks,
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
    # Asking for more than the layers have room for places what fits.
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


def test_route_counts_file_round_trip(tmp_path):
    counter = RouteCounter([0, 2], num_experts=4, top_k=2, device=torch.device("cpu"),
                           path=str(tmp_path / "counts.json"))
    counter.begin_step(decode_only=False)
    counter.sink(0).record(torch.tensor([[0, 1], [1, 3]]))
    counter.sink(2).record(torch.tensor([[2, 3], [2, 0]]))
    counter.begin_step(decode_only=True)
    counter.sink(0).record(torch.tensor([[3, 1]]))
    counter.sink(2).record(torch.tensor([[2, 1]]))
    counter.write()

    data = json.load(open(tmp_path / "counts.json"))
    assert data["format"] == ROUTE_COUNTS_FORMAT
    assert data["num_experts"] == 4 and data["top_k"] == 2
    assert data["layers"] == {"0": [1, 3, 0, 2], "2": [1, 1, 3, 1]}
    assert data["decode_layers"] == {"0": [0, 1, 0, 1], "2": [0, 1, 1, 0]}
    assert data["num_tokens"] == 3 and data["decode_num_tokens"] == 1
    assert load_route_counts(str(tmp_path / "counts.json")) == {
        0: [1, 3, 0, 2],
        2: [1, 1, 3, 1],
    }


def test_route_counts_skip_padding_rows():
    counter = RouteCounter([0], num_experts=4, top_k=2, device=torch.device("cpu"),
                           write=False)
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


def test_route_counts_drop_warmup():
    counter = RouteCounter([0], num_experts=2, top_k=1, device=torch.device("cpu"),
                           write=False)
    counter.sink(0).record(torch.tensor([[1], [1]]))  # warmup / capture
    counter.begin_step(decode_only=True)
    counter.sink(0).record(torch.tensor([[0]]))
    assert counter.counts[0].tolist() == [[0, 0], [1, 0]]


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_split_expert_banks_partitions_experts(tp_rank):
    # Shapes of one TP=2 shard of Qwen3.8-Flash-Next (hidden 2560,
    # intermediate 640 // 2) in the Marlin layout, 16 experts.
    num_experts, hidden, shard, group = 16, 2560, 320, 64
    gen = torch.Generator().manual_seed(tp_rank)
    tensors = [
        torch.randint(-(2**31), 2**31 - 1, (num_experts, hidden // 16, 2 * shard * 2),
                      dtype=torch.int32, generator=gen),
        torch.randint(-(2**31), 2**31 - 1, (num_experts, shard // 16, hidden * 2),
                      dtype=torch.int32, generator=gen),
        torch.rand((num_experts, hidden // group, 2 * shard), generator=gen).to(
            torch.bfloat16),
        torch.rand((num_experts, shard // group, hidden), generator=gen).to(
            torch.bfloat16),
    ]
    host_experts = [1, 4, 5, 15]
    gpu, host = split_expert_banks(tensors, host_experts, pin_memory=False)

    assert gpu.num_experts == 12 and host.num_experts == 4
    assert gpu.host is None and host.host is not None
    for bank, size in ((gpu, 12), (host, 4)):
        assert bank.w13.shape == (size, hidden // 16, 4 * shard)
        assert bank.w2.shape == (size, shard // 16, 2 * hidden)
        assert bank.w13_scale.shape == (size, hidden // group, 2 * shard)
        assert bank.w2_scale.shape == (size, shard // group, hidden)
        assert bank.expert_map.dtype == torch.int32
    # Every expert is in exactly one bank, at the index its map gives.
    for expert in range(num_experts):
        in_gpu, in_host = int(gpu.expert_map[expert]), int(host.expert_map[expert])
        assert (in_gpu >= 0) != (in_host >= 0)
        bank, index = (host, in_host) if expert in host_experts else (gpu, in_gpu)
        assert index >= 0
        for t, b in zip(tensors, (bank.w13, bank.w2, bank.w13_scale, bank.w2_scale)):
            assert torch.equal(b[index], t[expert])
    assert host.expert_map[host_experts].tolist() == [0, 1, 2, 3]


def test_moe_wna16_layer_splits_by_rankings(monkeypatch, tmp_path):
    """The loader path: a MoeWNA16 Marlin layer at TP=2 keeps the ranked
    experts in its host bank on both ranks, with the rank's shard shapes."""
    from tests.quantization import test_moe_wna16_marlin as harness
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.offload import OffloadConfig, UVAOffloadConfig
    from vllm.model_executor.layers.fused_moe.oracle import int_wna16
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        GPTQ_MARLIN_TILE,
    )

    monkeypatch.setattr(
        harness.ops, "gptq_marlin_moe_repack",
        harness._reference_gptq_marlin_moe_repack,
    )
    monkeypatch.setattr(int_wna16, "_MOE_WNA16_MARLIN_REPACK_CHUNK_BYTES", 32 << 20)
    hidden, intermediate, tp_size = 2560, 640, 2
    shard = intermediate // tp_size
    # Layer 0 of the harness; expert 1 is the least routed of its three.
    rankings = tmp_path / "rankings.json"
    rankings.write_text(json.dumps({"layers": {"0": [50, 3, 70]}}))
    vllm_config = VllmConfig(offload_config=OffloadConfig(uva=UVAOffloadConfig(
        moe_expert_rankings=str(rankings),
        # Room for one expert of this shard (1305600 bytes) but not two.
        moe_expert_offload_gb=0.0018,
        moe_expert_min_gpu=1, moe_expert_stage_tokens=7)))

    gen = torch.Generator().manual_seed(0)
    checkpoint = {
        sid: [harness._random_projection(gen, *(
            (intermediate, hidden) if sid == "w2" else (hidden, intermediate)))
            for _ in range(harness.NUM_EXPERTS)]
        for sid in ("w1", "w3", "w2")
    }
    for tp_rank in range(tp_size):
        layer = harness._make_layer(
            monkeypatch, hidden, intermediate, tp_size, tp_rank, "cpu")
        for sid, projections in checkpoint.items():
            prefix = "w2" if sid == "w2" else "w13"
            for expert, (qweight, scales, _) in enumerate(projections):
                for suffix, tensor in (("qweight", qweight), ("scales", scales)):
                    param = getattr(layer, f"{prefix}_{suffix}")
                    param.weight_loader(param, tensor, f"{prefix}_{suffix}", sid,
                                        expert)
        with set_current_vllm_config(vllm_config):
            layer.quant_method.process_weights_after_loading(layer)

        banks = layer.expert_banks
        assert isinstance(banks, ExpertBanks) and banks.stage_tokens == 7
        assert banks.host.expert_map.tolist() == [-1, 0, -1]
        assert banks.gpu.expert_map.tolist() == [0, -1, 1]
        tile = GPTQ_MARLIN_TILE
        assert layer.w13_qweight.shape == (2, hidden // tile, 2 * shard * tile // 8)
        assert banks.host.w13.shape == (1, hidden // tile, 2 * shard * tile // 8)
        assert banks.host.w2.shape == (1, shard // tile, hidden * tile // 8)
        assert layer.w13_weight is layer.w13_qweight
        assert banks.gpu.w13.data_ptr() == layer.w13_qweight.data_ptr()

        rank_slice = slice(tp_rank * shard, (tp_rank + 1) * shard)
        for expert in range(harness.NUM_EXPERTS):
            bank = banks.host if expert == 1 else banks.gpu
            i = int(bank.expert_map[expert])
            w13 = harness._dequantize_marlin(
                bank.w13[i], bank.w13_scale[i], size_k=hidden, size_n=2 * shard,
                group_size=layer.group_size)
            expected = torch.cat([checkpoint["w1"][expert][2][:, rank_slice],
                                  checkpoint["w3"][expert][2][:, rank_slice]], dim=1)
            assert torch.equal(w13, expected)
            w2 = harness._dequantize_marlin(
                bank.w2[i], bank.w2_scale[i], size_k=shard, size_n=hidden,
                group_size=layer.group_size)
            assert torch.equal(w2, checkpoint["w2"][expert][2][rank_slice])


# ---------------------------------------------------------------------------
# CUDA: two-bank Marlin MoE against the one-bank kernel.


def _random_marlin_layer(num_experts, hidden, inter, group, device):
    """Random bits are valid int4 Marlin tiles; the comparison only needs both
    paths to read the same experts."""
    gen = torch.Generator(device="cpu").manual_seed(0)

    def bits(*shape):
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32,
                             generator=gen).to(device)

    def scales(*shape):
        return (torch.rand(shape, generator=gen) / 64 + 1 / 256).to(
            torch.bfloat16).to(device)

    return [
        bits(num_experts, hidden // 16, 2 * inter * 2),
        bits(num_experts, inter // 16, hidden * 2),
        scales(num_experts, hidden // group, 2 * inter),
        scales(num_experts, inter // group, hidden),
    ]


def _activation(act, output, input, topk_ids=None, expert_map=None):
    apply_moe_activation(act, output, input)


def _one_bank(x, tensors, topk_weights, topk_ids, num_experts):
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        fused_marlin_moe,
    )
    from vllm.scalar_type import scalar_types

    w13, w2, s13, s2 = tensors
    return fused_marlin_moe(
        x, w13, w2, None, None, s13, s2, topk_weights, topk_ids,
        quant_type_id=scalar_types.uint4b8.id, global_num_experts=num_experts)


def _two_banks(x, banks, topk_weights, topk_ids, num_experts):
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        fused_marlin_moe_banks,
    )
    from vllm.scalar_type import scalar_types

    M, K = x.shape
    topk = topk_ids.shape[1]
    inter = banks[0].w2.shape[1] * 16
    cache13 = torch.empty(M * topk * max(2 * inter, K), dtype=x.dtype, device=x.device)
    cache2 = torch.empty(M * topk * max(inter, K), dtype=x.dtype, device=x.device)
    out = fused_marlin_moe_banks(
        x, banks, topk_weights, topk_ids, scalar_types.uint4b8.id, num_experts,
        MoEActivation.SILU, _activation, cache13, cache2)
    return out.view(M, topk, K).sum(dim=1)


def _routing(num_tokens, num_experts, topk, gen, device, prefer=None):
    scores = torch.rand(num_tokens, num_experts, generator=gen)
    if prefer is not None:
        scores[:, prefer] += 10  # route every token to these experts
    topk_weights, topk_ids = scores.topk(topk, dim=1)
    topk_weights = (topk_weights / topk_weights.sum(1, keepdim=True)).float()
    return topk_weights.to(device), topk_ids.to(torch.int32).to(device)


@pytest.mark.skipif(not _HAS_MARLIN_CUDA, reason="needs CUDA sm80+")
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 64, 1000])
@pytest.mark.parametrize("stage", [False, True])
def test_two_banks_match_one_bank(num_tokens, stage):
    device = torch.device("cuda")
    E, K, N, group, topk = 64, 2560, 320, 64, 10
    tensors = _random_marlin_layer(E, K, N, group, device)
    gen = torch.Generator().manual_seed(num_tokens)
    host_experts = sorted(torch.randperm(E, generator=gen)[:12].tolist())
    gpu, host = split_expert_banks(tensors, host_experts)
    banks = ExpertBanks(gpu, host, stage_tokens=1 if stage else 0)
    assert host.w13.is_cuda and host.host[0].is_pinned()

    x = (torch.randn(num_tokens, K, generator=gen) / 4).to(torch.bfloat16).to(device)
    # Make sure the host bank gets tokens.
    topk_weights, topk_ids = _routing(num_tokens, E, topk, gen, device,
                                      prefer=host_experts[:2])
    ref = _one_bank(x, tensors, topk_weights, topk_ids, E)
    out = _two_banks(x, banks.banks_for(num_tokens), topk_weights, topk_ids, E)
    torch.cuda.synchronize()
    assert torch.isfinite(ref).all()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not _HAS_MARLIN_CUDA, reason="needs CUDA sm80+")
def test_two_banks_in_cuda_graph():
    device = torch.device("cuda")
    E, K, N, group, topk, M = 64, 2560, 320, 64, 10, 4
    tensors = _random_marlin_layer(E, K, N, group, device)
    gen = torch.Generator().manual_seed(1)
    host_experts = list(range(0, E, 5))
    gpu, host = split_expert_banks(tensors, host_experts)
    # Staging is on: it must not happen inside the capture.
    banks = ExpertBanks(gpu, host, stage_tokens=1)

    x = torch.zeros(M, K, dtype=torch.bfloat16, device=device)
    topk_weights = torch.zeros(M, topk, dtype=torch.float32, device=device)
    topk_ids = torch.zeros(M, topk, dtype=torch.int32, device=device)
    out = torch.empty(M, K, dtype=torch.bfloat16, device=device)

    def step():
        out.copy_(_two_banks(x, banks.banks_for(M), topk_weights, topk_ids, E))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()  # warm up outside the capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()

    # Replays with routings that use the host bank, only the GPU bank, and both.
    for prefer in (host_experts[:3], [1, 2, 3, 4, 6, 7, 8, 9, 11, 12], None):
        w, ids = _routing(M, E, topk, gen, device, prefer=prefer)
        x.copy_((torch.randn(M, K, generator=gen) / 4).to(torch.bfloat16))
        topk_weights.copy_(w)
        topk_ids.copy_(ids)
        graph.replay()
        ref = _one_bank(x, tensors, topk_weights, topk_ids, E)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
