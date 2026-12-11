# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts split between GPU memory and pinned host memory.

UVA weight offloading (`cpu_offload_params`) places whole parameters, and one
MoE layer's routed experts are one parameter, so every token reads the
offloaded layers over the interconnect. Routing is skewed: a small share of
the (layer, expert) pairs takes a much smaller share of the selections. With
`moe_expert_rankings`, the least-routed pairs go to host memory instead, and
each MoE layer runs its experts as two banks: the experts in GPU memory and
the experts in host memory, each with its own weights, scales and expert map
from global expert id to bank index (-1 for the other bank's experts, as
expert parallelism masks non-local experts).
"""

import functools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.utils.mem_utils import format_gib
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

logger = init_logger(__name__)


@dataclass
class MarlinExpertBank:
    """Marlin weights and scales of a subset of a layer's routed experts."""

    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    # [global_num_experts] int32: index into this bank, or -1.
    expert_map: torch.Tensor
    # The pinned CPU tensors behind host-resident (UVA) weights, in the field
    # order above; None when the bank is in GPU memory.
    host: tuple[torch.Tensor, ...] | None = None

    @property
    def num_experts(self) -> int:
        return self.w13.shape[0]

    def staged(self) -> "MarlinExpertBank":
        """A copy of a host-resident bank in GPU memory. Stream-ordered, so the
        copy lives as long as the caller keeps it, typically one layer."""
        assert self.host is not None
        w13, w2, w13_scale, w2_scale = (
            torch.empty_like(t).copy_(h, non_blocking=True)
            for t, h in zip(
                (self.w13, self.w2, self.w13_scale, self.w2_scale), self.host
            )
        )
        return MarlinExpertBank(w13, w2, w13_scale, w2_scale, self.expert_map)


@dataclass
class ExpertBanks:
    """A MoE layer's routed experts as a GPU bank and a host bank."""

    gpu: MarlinExpertBank
    host: MarlinExpertBank
    # Steps with at least this many tokens run the host bank from a GPU copy
    # (MarlinExpertBank.staged); 0 never does.
    stage_tokens: int = 0

    def banks_for(self, num_tokens: int) -> tuple[MarlinExpertBank, ...]:
        host = self.host
        if (
            self.stage_tokens
            and num_tokens >= self.stage_tokens
            # A capture would bake in one step's copy, and the copy is the
            # host read the captured decode steps avoid.
            and not (host.w13.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            host = host.staged()
        return (self.gpu, host)


def load_route_counts(path: str) -> dict[int, list[int]]:
    """Per-layer routed-expert selection counts from a
    `moe_route_counts_path` file."""
    with open(path) as f:
        data = json.load(f)
    return {int(layer): list(row) for layer, row in data["layers"].items()}


def select_host_experts(
    counts: Mapping[int, Sequence[int]], num_host: int, min_gpu: int
) -> dict[int, list[int]]:
    """The `num_host` globally least-selected (layer, expert) pairs, leaving at
    least `min_gpu` experts of every layer on the GPU.

    Raw counts compare across layers because every token selects the same
    number of experts in every layer. Ties go to the lower layer, then the
    lower expert, so every TP rank derives the same placement.
    """
    pairs = sorted(
        (count, layer, expert)
        for layer, row in counts.items()
        for expert, count in enumerate(row)
    )
    room = {layer: max(0, len(row) - min_gpu) for layer, row in counts.items()}
    chosen: dict[int, list[int]] = {}
    for _, layer, expert in pairs:
        if num_host <= 0:
            break
        if room[layer] > 0:
            chosen.setdefault(layer, []).append(expert)
            room[layer] -= 1
            num_host -= 1
    return {layer: sorted(experts) for layer, experts in sorted(chosen.items())}


@functools.cache
def _host_expert_plan(
    path: str, num_host: int, min_gpu: int, expert_bytes: int
) -> dict[int, list[int]]:
    counts = load_route_counts(path)
    plan = select_host_experts(counts, num_host, min_gpu)
    placed = sum(len(v) for v in plan.values())
    total = sum(sum(row) for row in counts.values())
    host_selections = sum(counts[layer][e] for layer, es in plan.items() for e in es)
    sizes = [len(v) for v in plan.values()] or [0]
    logger.info(
        "Keeping %d routed experts (%s per GPU) in host memory across %d of %d "
        "MoE layers (%d to %d per layer); they took %.2f%% of the selections "
        "counted in %s.",
        placed,
        format_gib(placed * expert_bytes),
        len(plan),
        len(counts),
        min(sizes),
        max(sizes),
        100 * host_selections / max(total, 1),
        path,
    )
    if placed < num_host:
        logger.warning(
            "moe_expert_offload_gb asks for %d host-resident experts, but "
            "moe_expert_min_gpu leaves room for %d.",
            num_host,
            placed,
        )
    return plan


def plan_host_experts(
    layer_index: int, num_experts: int, expert_bytes: int
) -> list[int]:
    """Routed experts of layer `layer_index` that `moe_expert_rankings` and
    `moe_expert_offload_gb` place in host memory; empty when not configured."""
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return []
    uva = vllm_config.offload_config.uva
    if uva.moe_expert_rankings is None or uva.moe_expert_offload_gb <= 0:
        return []
    num_host = int(uva.moe_expert_offload_gb * (1 << 30)) // expert_bytes
    plan = _host_expert_plan(
        uva.moe_expert_rankings, num_host, uva.moe_expert_min_gpu, expert_bytes
    )
    host = plan.get(layer_index, [])
    if host and max(host) >= num_experts:
        raise ValueError(
            f"{uva.moe_expert_rankings} ranks expert {max(host)} of layer "
            f"{layer_index}, which has {num_experts} routed experts."
        )
    return host


def _expert_map(experts: torch.Tensor, num_experts: int) -> torch.Tensor:
    expert_map = torch.full(
        (num_experts,), -1, dtype=torch.int32, device=experts.device
    )
    expert_map[experts] = torch.arange(
        experts.numel(), dtype=torch.int32, device=experts.device
    )
    return expert_map


def split_expert_banks(
    tensors: Sequence[torch.Tensor],
    host_experts: Sequence[int],
    pin_memory: bool = True,
) -> tuple[MarlinExpertBank, MarlinExpertBank]:
    """Split `[E, ...]` (w13, w2, w13_scale, w2_scale) into a GPU bank of the
    experts not in `host_experts` and a pinned host bank of those that are.

    Each bank's tensors are fresh, so dropping the inputs frees the experts
    the GPU bank does not hold.
    """
    num_experts = tensors[0].shape[0]
    device = tensors[0].device
    host_ids = torch.tensor(sorted(host_experts), dtype=torch.long, device=device)
    is_host = torch.zeros(num_experts, dtype=torch.bool, device=device)
    is_host[host_ids] = True
    gpu_ids = torch.nonzero(~is_host).flatten()

    gpu = [t.index_select(0, gpu_ids) for t in tensors]
    host_cpu = []
    for t in tensors:
        cpu = torch.empty(
            (host_ids.numel(), *t.shape[1:]),
            dtype=t.dtype,
            device="cpu",
            # UVA needs pinned pages; a CPU layer reads them directly.
            pin_memory=pin_memory and device.type != "cpu",
        )
        cpu.copy_(t.index_select(0, host_ids))
        host_cpu.append(cpu)
    host = [
        get_accelerator_view_from_cpu_tensor(c) if device.type != "cpu" else c
        for c in host_cpu
    ]
    return (
        MarlinExpertBank(*gpu, _expert_map(gpu_ids, num_experts)),
        MarlinExpertBank(
            *host, _expert_map(host_ids, num_experts), host=tuple(host_cpu)
        ),
    )
