# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EXL3 routed experts of DeepSeek-V4.1 (nvidia/exl3.py).

A layer's experts go through `Exl3MoEMethod`'s own weight loader for every TP
rank of TP1, TP2 and TP4 (simulated on one GPU), with and without a pinned host
bank, and the ranks' partial outputs summed must equal the exl3_moe
extension's whole-layer kernel on the unsplit checkpoint tensors
(`fused_exl3_moe`, which the kernel repository holds to ExLlamaV3's own
dequantisation). Needs the extension on PYTHONPATH.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

exl3_ops = pytest.importorskip("exl3_moe.ops")

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(80)),
    reason="needs CUDA sm80+",
)

HIDDEN, INTER, TOPK, LIMIT = 1024, 2304, 6, 10.0


def random_experts(num_experts, hidden, inter, seed=0):
    """Checkpoint tensors of `num_experts` experts: {expert: {w: {name:
    tensor}}} with every bit pattern a valid trellis."""
    gen = torch.Generator().manual_seed(seed)

    def matrix(rows, cols):
        sign = lambda n: (torch.randint(0, 2, (n,), generator=gen) * 2 - 1).half()
        return {
            "trellis": torch.randint(
                -(2**15), 2**15 - 1, (cols // 16, rows // 16, 48),
                dtype=torch.int16, generator=gen,
            ),
            "suh": sign(cols),
            "svh": sign(rows) * (torch.rand(rows, generator=gen) + 0.5).half()
            / cols**0.5,
        }  # fmt: skip

    return {
        e: {"w1": matrix(inter, hidden), "w3": matrix(inter, hidden),
            "w2": matrix(hidden, inter)}
        for e in range(num_experts)
    }  # fmt: skip


def reference(x, experts, topk_weights, topk_ids, codebook):
    num = len(experts)
    pack = exl3_ops.prepare_experts(
        [experts[e]["w1"] for e in range(num)],
        [experts[e]["w3"] for e in range(num)],
        [experts[e]["w2"] for e in range(num)],
        codebook,
    )
    return exl3_ops.fused_exl3_moe(x, pack, topk_weights, topk_ids, swiglu_limit=LIMIT)


def load_rank(
    experts, tp_size, tp_rank, codebook, host_experts=(), hidden=HIDDEN, inter=INTER
):
    """A layer with this rank's slice, loaded through the method's loader."""
    from vllm.models.deepseek_v41.nvidia import exl3

    num = len(experts)
    moe = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(tp_size=tp_size, tp_rank=tp_rank,
                                            use_ep=False),
        num_experts=num, intermediate_size=inter, has_bias=False,
    )  # fmt: skip
    method = exl3.Exl3MoEMethod.__new__(exl3.Exl3MoEMethod)
    method.moe = moe
    method.codebook = codebook
    method.banks, method._layout, method._host = [], None, exl3.HostStaging()
    layer = torch.nn.Module()
    layer.layer_name = "model.layers.3.ffn.experts"
    layer.swiglu_limit = LIMIT
    plan, balanced = exl3.plan_host_experts, exl3.plan_host_experts_balanced
    exl3.plan_host_experts = lambda *a, **k: list(host_experts)
    exl3.plan_host_experts_balanced = lambda *a, **k: list(host_experts)
    try:
        with torch.device("cuda"):
            method.create_weights(layer, num, hidden, inter // tp_size, torch.bfloat16)
    finally:
        exl3.plan_host_experts = plan
        exl3.plan_host_experts_balanced = balanced
    marker = f"{codebook}"
    for e in range(num):
        for w in ("w1", "w3", "w2"):
            prefix = "w13" if w != "w2" else "w2"
            for kind in ("trellis", "suh", "svh"):
                param = getattr(layer, f"{prefix}_{kind}")
                assert param.weight_loader(
                    param, experts[e][w][kind], f"{prefix}_{kind}", w, e, True
                )
            param = getattr(layer, f"{prefix}_{marker}")
            assert param.weight_loader(param, None, f"{prefix}_{marker}", w, e, True)
    method.process_weights_after_loading(layer)
    return method


def routing(tokens, num_experts, gen, prefer=None):
    scores = torch.rand(tokens, num_experts, generator=gen)
    if prefer is not None:
        scores[:, prefer] += 10
    w, ids = scores.topk(TOPK, dim=1)
    return (w / w.sum(1, keepdim=True)).float().cuda(), ids.to(torch.int32).cuda()


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("codebook", ["mul1", "mcg"])
def test_rank_slices_sum_to_whole_layer(tp_size, host, codebook):
    from vllm.models.deepseek_v41.nvidia import exl3

    num = 12
    experts = random_experts(num, HIDDEN, INTER, seed=tp_size)
    host_experts = [1, 5, 6, 11] if host else []
    gen = torch.Generator().manual_seed(7)
    methods = [
        load_rank(experts, tp_size, r, codebook, host_experts) for r in range(tp_size)
    ]
    widths = [m.inter for m in methods]
    assert sum(widths) == INTER and all(w % 128 == 0 for w in widths)
    if tp_size == 4:
        # Layer 3: the two wide ranks rotate to ranks 2 and 3.
        assert widths == [512, 512, 640, 640]
    for m in methods:
        assert len(m.banks) == (2 if host else 1)
        if host:
            assert all(t.is_pinned() for t in m.banks[1].host.values())
            assert m.banks[1]["w13"].is_cuda  # UVA view of host memory
    for tokens in (1, 5, 64, 300):
        x = (torch.randn(tokens, HIDDEN, generator=gen)).to(torch.bfloat16).cuda()
        w, ids = routing(tokens, num, gen, prefer=host_experts[:2] or None)
        ref = reference(x, experts, w, ids, exl3.CODEBOOKS[codebook]).float()
        total = torch.zeros_like(ref)
        layer = SimpleNamespace()
        for m in methods:
            total += m.apply(layer, x, w, ids, None, None).float()
        err = (total - ref).norm() / ref.norm()
        assert torch.isfinite(total).all() and err < 1e-2, (tokens, err.item())


def test_intermediate_blocks():
    from vllm.models.deepseek_v41.nvidia.exl3 import intermediate_blocks

    assert [len(intermediate_blocks(2304, 4, r)) for r in range(4)] == [5, 5, 4, 4]
    assert [intermediate_blocks(2304, 4, r).start for r in range(4)] == [0, 5, 10, 14]
    # The wide ranks rotate: every rank is wide in half of the layers.
    assert [len(intermediate_blocks(2304, 4, r, 1)) for r in range(4)] == [4, 4, 5, 5]
    assert [intermediate_blocks(2304, 4, r, 1).start for r in range(4)] == [0, 4, 8, 13]
    wide = [sum(len(intermediate_blocks(2304, 4, r, layer)) for layer in range(40))
            for r in range(4)]  # fmt: skip
    assert wide == [180] * 4
    assert [len(intermediate_blocks(2304, 2, r)) for r in range(2)] == [9, 9]
    assert len(intermediate_blocks(2304, 1, 0)) == 18
    with pytest.raises(ValueError):
        intermediate_blocks(2300, 2, 0)


def test_cuda_graph_replay_matches_eager():
    num = 12
    experts = random_experts(num, HIDDEN, INTER, seed=3)
    method = load_rank(experts, 4, 1, "mul1", host_experts=[0, 2, 9])
    gen = torch.Generator().manual_seed(1)
    tokens = 4
    x = torch.zeros(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    w = torch.zeros(tokens, TOPK, dtype=torch.float32, device="cuda")
    ids = torch.zeros(tokens, TOPK, dtype=torch.int32, device="cuda")
    out = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    layer = SimpleNamespace()

    def step():
        out.copy_(method.apply(layer, x, w, ids, None, None))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for prefer in ([0, 2, 9], [3, 4, 5, 6, 7, 8], None):
        rw, rids = routing(tokens, num, gen, prefer=prefer)
        x.copy_(torch.randn(tokens, HIDDEN, generator=gen).to(torch.bfloat16))
        w.copy_(rw)
        ids.copy_(rids)
        graph.replay()
        eager = method.apply(layer, x, w, ids, None, None)
        torch.accelerator.synchronize()
        assert torch.equal(out, eager)


def test_reload_is_refused():
    experts = random_experts(4, HIDDEN, INTER, seed=5)
    method = load_rank(experts, 2, 0, "mul1", host_experts=[1])
    layer = torch.nn.Module()
    with pytest.raises(RuntimeError, match="not supported"):
        method.process_weights_after_loading(layer)
