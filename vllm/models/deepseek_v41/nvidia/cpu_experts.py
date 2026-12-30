# SPDX-License-Identifier: Apache-2.0
"""Routed experts of DeepSeek-V4.1's decoder layers computed on the host CPUs
(VLLM_DSV41_CPU_EXPERTS=1), for MXFP4 and EXL3 3-bit checkpoints.

TP rank 0 holds every expert in host memory, each cut across both NUMA nodes,
and returns the whole routed sum; the other ranks return zeros, so the layer's
TP all-reduce distributes it. No expert weight is in GPU memory. The DSpark
drafter's experts stay on the GPU."""

from __future__ import annotations

import glob
import json
import os
import struct
import tempfile
import time

import regex as re
import torch

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)

logger = init_logger(__name__)
_NAME = re.compile(
    r"(?:^|\.)layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.(\w+)$"
)
_loaded = False


def enabled() -> bool:
    return os.environ.get("VLLM_DSV41_CPU_EXPERTS", "0") == "1"


def is_cpu_expert_weight(name: str) -> bool:
    return enabled() and _NAME.search(name) is not None


def _load(model: str, max_tokens: int) -> None:
    global _loaded
    if _loaded:
        return
    import dsv41_cpu_experts as ext

    t0 = time.time()
    proj = {"1": 0, "3": 1, "2": 2}
    fmt, n = 4, 0
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as out:
        for path in sorted(glob.glob(os.path.join(model, "*.safetensors"))):
            with open(path, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
            for name, t in header.items():
                m = _NAME.search(name)
                if m is None or not name.startswith("layers."):
                    continue
                kind = m[4]
                if kind == "trellis":
                    fmt, kind = 3, "weight"
                elif kind not in ("weight", "scale", "suh", "svh"):
                    continue
                a, b = t["data_offsets"]
                out.write(
                    f"{m[1]} {m[2]} {proj[m[3]]} {kind} {path} {8 + size + a} {b - a}\n"
                )
                n += 1
    # Placement is by first touch (set_mempolicy is not permitted in the container),
    # which spills to the other node once one is full of cached checkpoint pages.
    for d in {model, get_current_vllm_config().model_config.model}:
        for path in glob.glob(os.path.join(d, "*.safetensors")):
            fd = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
    ext.load(
        out.name, fmt, int(os.environ.get("VLLM_DSV41_CPU_THREADS", "48")), max_tokens
    )
    os.unlink(out.name)
    # The two largest mappings are the nodes' halves.
    maps = []
    with open("/proc/self/numa_maps") as f:
        for line in f:
            pages = [int(m[1]) if (m := re.search(rf" N{i}=(\d+)", line)) else 0 for i in (0, 1)]
            maps.append((sum(pages), pages))
    for _, pages in sorted(maps, reverse=True)[:2]:
        remote = min(pages) / max(sum(pages), 1)
        (logger.warning if remote > 0.02 else logger.info)(
            "CPU experts: half with %.1f GiB on node 0, %.1f GiB on node 1 (%.0f%% remote)",
            pages[0] / 262144, pages[1] / 262144, remote * 100,
        )
    _loaded = True
    logger.info(
        "CPU experts: %d tensors, format %d-bit, loaded in %.0f s", n, fmt, time.time() - t0
    )


class _Stream:
    """GPU experts for prefill-sized steps, streamed from TP rank 0's host memory
    (MXFP4 only): every rank runs its slice with the Marlin MoE kernel, a group of
    experts at a time, from a few persistent buffers."""

    def __init__(self, rank: int, device: torch.device, path: str, layers: int):
        import dsv41_cpu_experts as ext

        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.fused_moe.expert_banks import expert_map_of
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            MarlinBankGemm,
        )
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            get_scale_perms,
        )
        from vllm.scalar_type import scalar_types

        self.ext = ext
        self.groups = int(os.environ.get("VLLM_DSV41_STREAM_GROUPS", "4"))
        num_slots = int(os.environ.get("VLLM_DSV41_STREAM_SLOTS", "2"))
        slot_bytes = ext.stream_slot_bytes(self.groups)
        self.slots = torch.empty(
            (num_slots, slot_bytes), dtype=torch.uint8, device=device
        )
        # Marlin's nibble order within a 16 x 64 tile, read off the repack op: each
        # input nibble carries 4 bits of its own index per pass.
        index = torch.arange(1024, device=device).view(64, 16)  # n << 4 | k
        perm = torch.zeros(1024, dtype=torch.int64, device=device)
        for shift in (0, 4, 8):
            nib = (index >> shift) & 15
            weight = (nib[:, ::2] | nib[:, 1::2] << 4).to(torch.uint8).contiguous()
            packed = ops.gptq_marlin_repack(
                b_q_weight=weight.view(torch.int32).T.contiguous(),
                size_k=16,
                size_n=64,
                num_bits=4,
            )
            b = packed.contiguous().view(-1).view(torch.uint8).long()
            perm |= torch.stack((b & 15, b >> 4), 1).view(-1) << shift
        assert perm.sort().values.equal(index.view(-1))
        self.perm = perm.to(torch.uint16)
        sperm = torch.tensor(get_scale_perms()[0], device=device).view(-1)
        sperm = torch.cat([sperm + i for i in range(0, 64, sperm.numel())])
        self.sperm = sperm.view(-1, 4)[:, [0, 2, 1, 3]].reshape(-1).to(torch.uint8)
        ext.stream_init(
            path, rank, self.groups, layers, self.slots, self.perm, self.sperm
        )
        self.per_group = 384 // self.groups
        self.maps = [
            expert_map_of(
                torch.arange(g * self.per_group, (g + 1) * self.per_group, device=device),
                384,
            )
            for g in range(self.groups)
        ]
        self.gemm = MarlinBankGemm(scalar_types.float4_e2m1f.id, device)
        self.requested: int | None = None
        # Rows of expert output held at a time; 0 keeps all of a step's rows.
        self.split_rows = int(os.environ.get("VLLM_DSV41_STREAM_SPLIT_ROWS", "0"))

    def _bank(self, group: int, down: bool):
        from vllm.model_executor.layers.fused_moe.expert_banks import ExpertBank

        slot = self.slots[
            self.ext.stream_acquire(torch.cuda.current_stream().cuda_stream)
        ]
        e, n, k = self.per_group, *((5120, 576) if down else (1152, 5120))
        wb, sb = e * n * k // 2, e * n * k // 32
        name = "w2" if down else "w13"
        return ExpertBank(
            {
                name: slot[:wb].view(torch.int32).view(e, k // 16, 2 * n),
                f"{name}_scale": slot[wb : wb + sb]
                .view(torch.float8_e8m0fnu)
                .view(e, k // 32, n),
            },
            self.maps[group],
        )

    def run(self, layer, next_layer, x, topk_weights, topk_ids, activation, limit):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.fused_moe.activation import (
            ApplyMoEActivationConfig,
            apply_moe_activation,
        )
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size,
        )

        if self.requested is not None and self.requested != layer:
            raise RuntimeError(f"streamed layer {self.requested}, running {layer}")
        if self.requested is None:
            self.ext.stream_request(layer)
        self.requested = next_layer
        if next_layer is not None:
            self.ext.stream_request(next_layer)
        m, topk = topk_ids.shape
        if self.split_rows:
            return self._run_split(x, topk_weights, topk_ids, activation, limit)
        cache13 = x.new_empty((m * topk, 5120))
        cache2 = x.new_empty((m * topk, 576))
        out1 = cache13.view(-1)[: m * topk * 1152].view(-1, 1152)
        block = self.gemm.block_size_m(m, topk, 384)
        routing = [
            moe_align_block_size(topk_ids, block, 384, g, ignore_invalid_experts=True)
            for g in self.maps
        ]
        release = lambda: self.ext.stream_release(torch.cuda.current_stream().cuda_stream)  # noqa: E731
        for g in range(self.groups):
            bank = self._bank(g, False)
            self.gemm.gemm1(bank, x, out1, routing[g], block, topk_weights, topk, False)
            release()
        apply_moe_activation(
            activation,
            cache2,
            out1,
            activation_config=ApplyMoEActivationConfig(clamp_limit=limit),
            topk_ids=topk_ids,
        )
        for g in range(self.groups):
            bank = self._bank(g, True)
            self.gemm.gemm2(bank, cache2, cache13, routing[g], block, topk_weights, True)
            release()
        out = torch.empty_like(x)
        ops.moe_sum(cache13.view(m, topk, 5120), out)
        return out


    def _run_split(self, x, topk_weights, topk_ids, activation, limit):
        """`run` with the experts' outputs added to the sum `split_rows` rows at a
        time instead of kept for all (token, expert) pairs."""
        from vllm.model_executor.layers.fused_moe.activation import (
            ApplyMoEActivationConfig,
            apply_moe_activation,
        )
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size,
        )

        m, topk = topk_ids.shape
        out1 = x.new_empty((m * topk, 1152))
        cache2 = x.new_empty((m * topk, 576))
        block = self.gemm.block_size_m(m, topk, 384)
        release = lambda: self.ext.stream_release(torch.cuda.current_stream().cuda_stream)  # noqa: E731
        for g in range(self.groups):
            routing = moe_align_block_size(
                topk_ids, block, 384, self.maps[g], ignore_invalid_experts=True
            )
            bank = self._bank(g, False)
            self.gemm.gemm1(bank, x, out1, routing, block, topk_weights, topk, False)
            release()
        apply_moe_activation(
            activation,
            cache2,
            out1,
            activation_config=ApplyMoEActivationConfig(clamp_limit=limit),
            topk_ids=topk_ids,
        )
        del out1, routing
        # Pairs in expert order, so that a piece holds few, long runs of an expert.
        flat, weights = topk_ids.reshape(-1), topk_weights.reshape(-1, 1)
        order = torch.argsort(flat, stable=True)
        group = torch.where(flat < 0, self.groups, flat // self.per_group)
        counts = torch.bincount(group, minlength=self.groups + 1).tolist()
        start = m * topk - sum(counts[: self.groups])  # ids < 0 sort first
        acc = torch.zeros((m, 5120), dtype=torch.float32, device=x.device)
        rows = min(self.split_rows, max(counts[: self.groups]))
        buf = x.new_empty((rows, 5120))
        for g in range(self.groups):
            bank = self._bank(g, True)
            end = start + counts[g]
            for a in range(start, end, self.split_rows):
                pairs = order[a : min(a + self.split_rows, end)]
                n = pairs.numel()
                ids = flat[pairs].view(-1, 1)
                routing = moe_align_block_size(
                    ids, block, 384, self.maps[g], ignore_invalid_experts=True
                )
                self.gemm.gemm2(
                    bank, cache2[pairs], buf[:n], routing, block, weights[pairs], True
                )
                acc.index_add_(0, pairs // topk, buf[:n].float())
            start = end
            release()
        return acc.to(x.dtype)


_stream: _Stream | None = None


class CpuExpertsMethod(FusedMoEMethodBase):
    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        from vllm.model_executor.models.utils import extract_layer_index

        parallel = self.moe.moe_parallel_config
        if parallel.use_ep or (num_experts, hidden_size) != (384, 5120):
            raise ValueError("CPU experts: unsupported expert layout")
        self.layer_index = extract_layer_index(layer.layer_name)
        self.first = parallel.tp_rank == 0
        config = get_current_vllm_config()
        self.model = config.model_config.model
        self.max_tokens = config.scheduler_config.max_num_batched_tokens
        self.tp_rank = parallel.tp_rank
        # Steps with at least this many tokens stream the experts to the GPUs.
        self.stream_tokens = int(os.environ.get("VLLM_DSV41_STREAM_TOKENS", "0"))
        hf = config.model_config.hf_text_config
        # From the last KV source layer on, prefill steps run only each request's
        # last rows, so only the layers before it are streamed ahead.
        self.stream_layers = max(hf.kv_source_layer_ids)
        self.next_layer = (
            self.layer_index + 1
            if self.layer_index + 1 < self.stream_layers
            else None
        )
        self.limit = float(getattr(hf, "swiglu_limit", 0) or 10.0)

    def process_weights_after_loading(self, layer) -> None:
        global _stream
        if self.first:
            _load(
                os.environ.get("VLLM_DSV41_CPU_EXPERTS_DIR") or self.model,
                self.max_tokens,
            )
        if self.stream_tokens and _stream is None:
            device = torch.device("cuda", torch.cuda.current_device())
            _stream = _Stream(
                self.tp_rank,
                device,
                f"/dev/shm/dsv41-ring-{os.getppid()}",
                self.stream_layers,
            )

    def get_fused_moe_quant_config(self, layer):
        return None

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        if shared_experts is not None:
            from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
                SharedExpertsOrder,
            )

            shared_experts(
                shared_experts_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
            )
        if (
            _stream is not None
            and self.layer_index < self.stream_layers
            and x.shape[0] >= self.stream_tokens
            and not torch.cuda.is_current_stream_capturing()
        ):
            return _stream.run(
                self.layer_index,
                self.next_layer,
                x,
                topk_weights.to(torch.float32),
                topk_ids,
                self.moe.activation,
                self.limit,
            )
        if not self.first:
            return torch.zeros_like(x)
        import dsv41_cpu_experts as ext

        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        ext.moe(
            self.layer_index,
            x.to(torch.bfloat16).contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            out,
            torch.cuda.current_stream().cuda_stream,
        )
        return out.to(x.dtype)
