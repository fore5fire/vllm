# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Counts of how often each routed expert is selected while serving.

The counts feed `UVAOffloadConfig.moe_expert_rankings`, which keeps the least
routed experts in host memory. They accumulate in a device tensor from inside
the router, so decode steps replayed from CUDA graphs are counted too, and are
read back on the host only between steps.
"""

import json
import os
import time

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

logger = init_logger(__name__)

ROUTE_COUNTS_FORMAT = "vllm-moe-route-counts"

# Second index of RouteCounter.counts.
_MIXED_STEPS = 0
_DECODE_STEPS = 1


class RouteCountSink:
    """One MoE layer's slice of a RouteCounter, called by its router with the
    logical top-k expert ids of every forward."""

    def __init__(self, counts: torch.Tensor, phase_offset: torch.Tensor):
        # [2 * num_experts]: mixed steps, then decode-only steps.
        self.counts = counts
        self.phase_offset = phase_offset

    def record(self, topk_ids: torch.Tensor) -> None:
        # Only device ops: this runs inside captured CUDA graphs. Rows that are
        # CUDA graph or DP padding are not tokens and must not be counted.
        valid = topk_ids >= 0
        if is_forward_context_available():
            is_padding = get_forward_context().is_padding
            if is_padding is not None and is_padding.shape[0] >= topk_ids.shape[0]:
                valid &= ~is_padding[: topk_ids.shape[0]].unsqueeze(1)
        index = topk_ids.clamp(min=0).to(torch.int64) + self.phase_offset
        self.counts.index_add_(0, index.flatten(), valid.flatten().to(torch.int64))


class RouteCounter:
    """Per-layer routed-expert selection counts of one worker."""

    def __init__(
        self,
        layer_ids: list[int],
        num_experts: int,
        top_k: int,
        device: torch.device,
        path: str | None = None,
        interval_s: float = 60.0,
        write: bool = True,
    ):
        self.layer_ids = sorted(layer_ids)
        self.num_experts = num_experts
        self.top_k = top_k
        self.path = path
        self.interval_s = interval_s
        self.should_write = write and path is not None
        num_rows = max(self.layer_ids) + 1 if self.layer_ids else 0
        self.counts = torch.zeros(
            (num_rows, 2, num_experts), dtype=torch.int64, device=device
        )
        # Offset added to expert ids, selecting the decode-only or mixed half
        # of a layer's counts; written between steps, read by captured graphs.
        self.phase_offset = torch.zeros((), dtype=torch.int64, device=device)
        self._decode_only = False
        self._started = False
        self._last_write = time.monotonic()

    def sink(self, layer_id: int) -> RouteCountSink:
        return RouteCountSink(self.counts[layer_id].view(-1), self.phase_offset)

    def begin_step(self, decode_only: bool) -> None:
        """Called before each scheduled (non-dummy) forward."""
        if not self._started:
            # Drop what warmup, profiling and graph capture routed.
            self.counts.zero_()
            self._started = True
        if decode_only != self._decode_only:
            self.phase_offset.fill_(self.num_experts if decode_only else 0)
            self._decode_only = decode_only
        if (
            self.should_write
            and time.monotonic() - self._last_write >= self.interval_s
        ):
            self.write()

    def to_json(self) -> dict:
        counts = self.counts.cpu()
        decode = {str(i): counts[i, _DECODE_STEPS].tolist() for i in self.layer_ids}
        total = {
            str(i): (counts[i, _MIXED_STEPS] + counts[i, _DECODE_STEPS]).tolist()
            for i in self.layer_ids
        }

        def num_tokens(layers: dict[str, list[int]]) -> int:
            # Every token selects top_k experts in every layer.
            return sum(next(iter(layers.values()), [])) // self.top_k

        return {
            "format": ROUTE_COUNTS_FORMAT,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "num_tokens": num_tokens(total),
            "layers": total,
            "decode_num_tokens": num_tokens(decode),
            "decode_layers": decode,
        }

    def write(self) -> None:
        self._last_write = time.monotonic()
        if not self.should_write or not self._started:
            return
        assert self.path is not None
        data = self.to_json()
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self.path)
        logger.debug("Wrote routed-expert counts of %d tokens", data["num_tokens"])


def maybe_create_route_counter(
    vllm_config: VllmConfig, model: nn.Module, device: torch.device
) -> RouteCounter | None:
    """Attach a RouteCounter to the routers of `model` when
    `moe_route_counts_path` is set."""
    from vllm.distributed.parallel_state import (
        get_dp_group,
        get_pp_group,
        get_tensor_model_parallel_rank,
    )
    from vllm.model_executor.layers.fused_moe.layer import MoERunner
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

    uva = vllm_config.offload_config.uva
    if uva.moe_route_counts_path is None:
        return None

    runners = [
        m
        for m in model.modules()
        if isinstance(m, MoERunner) and isinstance(m.router, BaseRouter)
    ]
    if not runners:
        logger.warning("moe_route_counts_path is set but the model has no MoE router")
        return None

    write = (
        get_tensor_model_parallel_rank() == 0
        and get_pp_group().is_first_rank
        and get_dp_group().rank_in_group == 0
    )
    counter = RouteCounter(
        layer_ids=[r.layer_id for r in runners],
        num_experts=runners[0].router.global_num_experts,
        top_k=runners[0].router.top_k,
        device=device,
        path=uva.moe_route_counts_path,
        interval_s=uva.moe_route_counts_interval_s,
        write=write,
    )
    for runner in runners:
        runner.router.route_count_sink = counter.sink(runner.layer_id)
    logger.info(
        "Counting routed-expert selections of %d MoE layers into %s",
        len(runners),
        uva.moe_route_counts_path,
    )
    return counter
