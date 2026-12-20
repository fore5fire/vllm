# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exactness + microbench: custom all-reduce followed by the tiled3 wide-residual
kernel vs the one-kernel sm80 TP=2 version, both replayed from CUDA graphs.

  CUDA_VISIBLE_DEVICES=<two NVLinked sm80 GPUs> torchrun --nproc-per-node 2 \
      benchmarks/kernels/bench_sm80_allreduce_wide_residual.py

Env: ROWS (comma list), VAR (variant-name filter), GEMM=1 (a GEMM produces each
partial, as the row-parallel projection does), PARTS=1 (also time the
all-reduce and the norm kernel alone), ITERS (calls per graph).
"""

import os

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce  # noqa: E402
from vllm.distributed import parallel_state as ps  # noqa: E402

cfg = VllmConfig()
with set_current_vllm_config(cfg):
    ps.init_distributed_environment(2, rank, "env://", local, "nccl")
    ps.initialize_model_parallel(2, 1)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual_sm80 import (  # noqa: E402
    Sm80AllReduceWideResidual,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (  # noqa: E402
    _fused_wide_write_read_rms_norm,
    _fused_wide_write_read_rms_norm_fake,
)

dev = torch.device("cuda", local)
H, S = 3072, 3
tp = get_tp_group()
assert (
    tp.device_communicator.ca_comm is not None
    and not tp.device_communicator.ca_comm.disabled
)
ws = Sm80AllReduceWideResidual(
    rank=tp.rank_in_group,
    cpu_group=tp.cpu_group,
    max_rows=256,
    num_streams=S,
    device=dev,
)
ITERS = int(os.environ.get("ITERS", "40"))
GEMM = int(os.environ.get("GEMM", "0"))
g = torch.Generator(device=dev)
g.manual_seed(1234)


def rnd(*shape, dtype=torch.bfloat16, scale=1.0):
    return (torch.randn(*shape, device=dev, generator=g) * scale).to(dtype)


# Shared (identical on both ranks) params; per-rank partials differ.
torch.manual_seed(0)
read_logit = torch.randn(S, device=dev)
read_logit2 = torch.randn(S, device=dev)
write_logit = torch.randn(S, device=dev)
ret_logit = torch.randn(S, device=dev)
weight = (1 + 0.1 * torch.randn(H, device=dev)).bfloat16()
weight2 = (1 + 0.1 * torch.randn(H, device=dev)).bfloat16()
max_forget, eps = 0.5, 1e-5

# variants: (extra_update, read2, store_normed, store_normed2)
VARIANTS = {
    "mixer->ffn (1 read)": (False, False, True, False),
    "ffn->next (2 reads, extra)": (True, True, True, True),
    "store_normed=False": (False, False, False, False),
}


def make_inputs(rows):
    torch.manual_seed(100 + rows)
    streams = torch.randn(rows, S * H, device=dev)
    extra = torch.randn(rows, H, device=dev).bfloat16()
    torch.manual_seed(200 + rows + 7 * tp.rank_in_group)
    partial = torch.randn(rows, H, device=dev).bfloat16()
    return streams, extra, partial


def old(streams, partial, extra, v):
    ex, r2, sn, sn2 = v
    red = tensor_model_parallel_all_reduce(partial)
    return _fused_wide_write_read_rms_norm(
        streams,
        red,
        extra if ex else None,
        write_logit,
        ret_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        sn,
        False,
        read_logit2 if r2 else None,
        weight2 if r2 else None,
        eps,
        sn2,
        False,
    )


def new(streams, partial, extra, v):
    ex, r2, sn, sn2 = v
    outs = _fused_wide_write_read_rms_norm_fake(
        streams,
        partial,
        extra if ex else None,
        write_logit,
        ret_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        sn,
        False,
        read_logit2 if r2 else None,
        weight2 if r2 else None,
        eps,
        sn2,
        False,
    )
    ws.run_into(
        partial=partial,
        streams=streams,
        extra_update=extra if ex else None,
        write_logit=write_logit,
        retention_logit=ret_logit,
        max_forget=max_forget,
        read_logit=read_logit,
        weight=weight,
        eps=eps,
        store_normed=sn,
        read_logit2=read_logit2 if r2 else None,
        weight2=weight2 if r2 else None,
        eps2=eps,
        store_normed2=sn2,
        new_streams=outs[0],
        out=outs[1],
        out2=outs[4],
    )
    return outs


def ar_only(streams, partial, extra, v):
    r = tensor_model_parallel_all_reduce(partial)
    return (r, r[:0], r[:0], r[:0], r[:0])


def norm_only(streams, partial, extra, v):
    ex, r2, sn, sn2 = v
    return _fused_wide_write_read_rms_norm(
        streams,
        partial,
        extra if ex else None,
        write_logit,
        ret_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        sn,
        False,
        read_logit2 if r2 else None,
        weight2 if r2 else None,
        eps,
        sn2,
        False,
    )


def cmp(a, b):
    res = {}
    for name, i in (("new_streams", 0), ("out", 1), ("out2", 4)):
        x, y = a[i], b[i]
        if x.numel() == 0:
            continue
        res[name] = (torch.equal(x, y), (x.float() - y.float()).abs().max().item())
    return res


results = {}
for rows in [int(x) for x in os.environ.get("ROWS", "10,40,128,256").split(",")]:
    streams, extra, partial = make_inputs(rows)
    wgt = rnd(H // 2, H, scale=0.02) if GEMM else None
    act = rnd(rows, H // 2) if GEMM else None
    for vname, v in [
        kv for kv in VARIANTS.items() if os.environ.get("VAR", "") in kv[0]
    ]:
        # eager exactness
        a = old(streams, partial, extra, v)
        b = new(streams, partial, extra, v)
        torch.cuda.synchronize()
        ex = cmp(a, b)
        times = {}
        for pname, fn in (("old", old), ("new", new)) + (
            (("ar", ar_only), ("norm", norm_only)) if os.environ.get("PARTS") else ()
        ):
            for _ in range(3):
                fn(streams, partial, extra, v)
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with ps.graph_capture(dev) as gc:
                if GEMM:
                    with torch.cuda.stream(gc.stream):
                        torch.matmul(act, wgt)
                    torch.cuda.synchronize()
                with torch.cuda.graph(graph, stream=gc.stream):
                    outs = []
                    for _ in range(ITERS):
                        p = torch.matmul(act, wgt) if GEMM else partial
                        o = fn(streams, p, extra, v)
                    outs.append(o)
            torch.cuda.synchronize()
            dist.barrier()
            for _ in range(5):
                graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            st, en = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            N = 50
            st.record()
            for _ in range(N):
                graph.replay()
            en.record()
            torch.cuda.synchronize()
            times[pname] = st.elapsed_time(en) * 1000 / N / ITERS
            if pname == "old":
                go = [t.clone() for t in outs[-1]]
            elif pname == "new":
                gn = [t.clone() for t in outs[-1]]
            del graph
        # graph-replayed exactness (last iteration outputs)
        exg = cmp(go, gn)
        results[(rows, vname)] = (times, ex, exg)
        if rank == 0:
            exact = all(x[0] for x in ex.values()) and all(x[0] for x in exg.values())
            parts = (
                f"ar {times['ar']:6.2f} norm {times['norm']:6.2f} "
                if "ar" in times
                else ""
            )
            print(
                f"rows={rows:4d} {vname:28s} old {times['old']:6.2f} us  "
                f"new {times['new']:6.2f} us  "
                f"save {times['old'] - times['new']:6.2f} us {parts}exact={exact}",
                flush=True,
            )
# Cross-rank: both ranks must hold identical outputs.
streams, extra, partial = make_inputs(128)
o = new(streams, partial, extra, (True, True, True, True))
gath = [torch.empty_like(o[1]) for _ in range(2)]
dist.all_gather(gath, o[1], group=tp.device_group)
if rank == 0:
    print("cross-rank out identical:", torch.equal(gath[0], gath[1]))
dist.barrier()
ps.destroy_model_parallel()
ps.destroy_distributed_environment()
