# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts split between GPU memory and pinned host memory.

UVA weight offloading (`cpu_offload_params`) places whole parameters, and one
MoE layer's routed experts are one parameter, so every token reads the
offloaded layers over the interconnect. Routing is skewed: a small share of
the (layer, expert) pairs takes a much smaller share of the selections. With
`moe_expert_offload_gb`, the least-routed pairs (by `moe_expert_rankings`)
go to host memory instead, and each MoE layer runs its experts as two banks:
the experts in GPU memory and the experts in host memory, each with its own
weight tensors and expert map from global expert id to bank index (-1 for the
other bank's experts, as expert parallelism masks non-local experts).

Nothing here depends on the expert weight format. A bank holds whatever
`[E, ...]` tensors its kernel reads, by name, and `fused_moe_banks` runs the
two grouped GEMMs of every bank through a `BankGemm`, which owns the kernel
call; `MarlinBankGemm` (experts/marlin_moe.py) is one.
"""

import functools
import json
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.utils.mem_utils import format_gib

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# Host memory


def empty_pinned(
    shape: Sequence[int],
    dtype: torch.dtype,
    row_heat: Sequence[int] | None = None,
    node: int | None = None,
) -> torch.Tensor:
    """An uninitialized CPU tensor in page-locked memory of exactly its size.

    `torch.empty(..., pin_memory=True)` takes blocks from the caching host
    allocator, which rounds every request up to a power of two (vLLM issue
    #58178): a 0.8 GiB bank would hold 1 GiB of locked memory. Registering a
    plain allocation with CUDA locks only its own pages; they stay registered
    until the tensor's storage is freed.

    `node`: register from that NUMA node's CPUs. Registration faults every
    page in from the calling thread, so the pages land on its node (while it
    has room) instead of the node of the caller.
    """
    tensor = torch.empty(tuple(shape), dtype=dtype, device="cpu")
    if row_heat is not None:
        # Placed and registered later, hottest rows first.
        _pending.append((tensor, list(row_heat)))
        return tensor
    if node is None:
        _register_pinned(tensor)
        return tensor
    import os

    affinity = os.sched_getaffinity(0)
    os.sched_setaffinity(0, _node_cpus(node))
    try:
        _register_pinned(tensor)
    finally:
        os.sched_setaffinity(0, affinity)
    return tensor


# Host tensors allocated with `row_heat`, not touched or registered yet.
_pending: list[tuple[torch.Tensor, list[int]]] = []


def place_pending_host_memory(
    drop_cache_files: Sequence[str] = (), node: int | None = None
) -> None:
    """Touch the rows of every pending `empty_pinned(..., row_heat=...)`
    tensor of this process, hottest (most-routed) first over all of them,
    then register them with CUDA.

    The GPUs read host memory on their own NUMA node ~1.5x faster when they
    all read at once (15 against 10 GB/s each on the 4x A100 box), and pages
    go to the node of the thread that first touches them (the workers run on
    the GPUs' node) until it is full. The container forbids mbind, so the
    order of first touch decides which experts get the near node. The page
    cache of `drop_cache_files` (the checkpoint, read at every start) is
    dropped first: the kernel does not reclaim it for an allocation that can
    spill to another node.

    `node`: touch from that NUMA node's CPUs instead. One node's memory
    serves at most ~60 GB/s to all four GPUs (15 GB/s each); with two GPUs
    reading each node, the box measured 25 GB/s each from the GPUs' own node
    and ~19 GB/s from the other.
    """
    import os

    if not _pending:
        return
    for path in drop_cache_files:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    order = sorted(
        (-heat, i, row)
        for i, (_, heats) in enumerate(_pending)
        for row, heat in enumerate(heats)
    )
    affinity = os.sched_getaffinity(0)
    if node is not None:
        os.sched_setaffinity(0, _node_cpus(node))
    try:
        # memset on this thread: torch's CPU kernels would run on its
        # intra-op threads, which keep their own affinity.
        for _, i, row in order:
            _touch(_pending[i][0][row])
    finally:
        os.sched_setaffinity(0, affinity)
    for tensor, _ in _pending:
        _register_pinned(tensor)
    _pending.clear()


def _touch(row: torch.Tensor) -> None:
    import ctypes

    ctypes.memset(row.data_ptr(), 0, row.numel() * row.element_size())


def _node_cpus(node: int) -> set[int]:
    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        spec = f.read().strip()
    cpus: set[int] = set()
    for part in spec.split(","):
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def host_numa_node() -> int | None:
    """The NUMA node of this TP rank's host experts, from
    VLLM_EXPERT_BANKS_NUMA (comma-separated, one node per TP rank)."""
    import vllm.envs as envs

    spec = envs.VLLM_EXPERT_BANKS_NUMA
    if not spec:
        return None
    from vllm.distributed import get_tensor_model_parallel_rank

    nodes = [int(n) for n in spec.split(",")]
    return nodes[get_tensor_model_parallel_rank() % len(nodes)]


def _register_pinned(tensor: torch.Tensor) -> None:
    nbytes = tensor.untyped_storage().nbytes()
    if nbytes == 0:
        return
    cudart = torch.cuda.cudart()
    ptr = tensor.untyped_storage().data_ptr()
    # cudaHostRegisterDefault: mapped and portable under UVA.
    err = cudart.cudaHostRegister(ptr, nbytes, 0)
    if int(err) != 0:
        raise RuntimeError(
            f"cudaHostRegister of {format_gib(nbytes)} GiB failed with error "
            f"{int(err)}; is the locked-memory limit (ulimit -l) too low?"
        )
    # The storage outlives every view of it, so unregister when it goes.
    weakref.finalize(tensor.untyped_storage(), cudart.cudaHostUnregister, ptr)


def _accelerator_view(cpu_tensor: torch.Tensor) -> torch.Tensor:
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    return get_accelerator_view_from_cpu_tensor(cpu_tensor)


class HostStaging:
    """A layer's host experts in checkpoint layout while its weights load.

    The weight loaders reach these tensors only through this holder, and
    `release()` frees their memory once the experts are converted into their
    bank: the loaders themselves outlive loading (vLLM keeps them on the
    parameters for reloads), so a tensor they held directly would stay
    allocated next to its converted copy. Banks are built once: a reload,
    which would have to write memory captured CUDA graphs still read, is
    refused.
    """

    def __init__(self) -> None:
        self.tensors: dict[str, torch.Tensor] = {}
        self.released = False

    def check_loading(self) -> None:
        if self.released:
            raise RuntimeError(
                "Reloading the weights of a MoE layer whose routed experts are "
                "split between GPU and host memory (moe_expert_offload_gb) is "
                "not supported; restart the server instead."
            )

    def get(self, name: str) -> torch.Tensor:
        self.check_loading()
        return self.tensors[name]

    def release(self, free: bool = True) -> None:
        """End loading. With `free`, also free the staged memory, where some
        other reference to the tensors remains too; without, the tensors
        live on as the host bank itself."""
        if free:
            for tensor in self.tensors.values():
                if tensor.device.type == "cpu":
                    tensor.untyped_storage().resize_(0)
        self.tensors.clear()
        self.released = True


# ---------------------------------------------------------------------------
# Banks


@dataclass
class ExpertBank:
    """Some of a layer's routed experts, in whatever tensors their kernel
    reads.

    `tensors` maps a kernel-defined name (e.g. "w13", "w2_scale") to an
    `[num_experts_in_bank, ...]` tensor the GPU can read: GPU memory, or a UVA
    view of `host[name]`.
    """

    tensors: dict[str, torch.Tensor]
    # [global_num_experts] int32: index into this bank, or -1.
    expert_map: torch.Tensor
    # The pinned CPU tensors behind host-resident (UVA) tensors, by the same
    # names; None when the bank is in GPU memory.
    host: dict[str, torch.Tensor] | None = None
    # Kernel-defined format id where banks of one layer differ (EXL3: the
    # codebook); None: the layer's own.
    codebook: int | None = None

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.tensors[name]

    def get(self, name: str) -> torch.Tensor | None:
        return self.tensors.get(name)

    @property
    def num_experts(self) -> int:
        return next(iter(self.tensors.values())).shape[0]

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors.values())

    def staged(self) -> "ExpertBank":
        """A GPU-memory copy of a host-resident bank. Stream-ordered, so the
        copy lives as long as the caller keeps it, typically one layer."""
        assert self.host is not None
        return ExpertBank(
            {
                name: torch.empty_like(t).copy_(self.host[name], non_blocking=True)
                for name, t in self.tensors.items()
            },
            self.expert_map,
        )


@dataclass
class ExpertBanks:
    """A MoE layer's routed experts as a GPU bank and a host bank."""

    gpu: ExpertBank
    host: ExpertBank
    # Steps with at least this many tokens run the host bank from a GPU copy
    # (ExpertBank.staged); 0 never does.
    stage_tokens: int = 0

    def banks_for(self, num_tokens: int) -> tuple[ExpertBank, ...]:
        host = self.host
        if (
            self.stage_tokens
            and num_tokens >= self.stage_tokens
            # A capture would bake in one step's copy, and the copy is the
            # host read the captured decode steps avoid.
            and not torch.cuda.is_current_stream_capturing()
        ):
            host = host.staged()
        return (self.gpu, host)


def expert_map_of(experts: torch.Tensor, num_experts: int) -> torch.Tensor:
    """`[num_experts]` int32 map from global expert id to the position of
    that id in `experts`, -1 for ids not in it."""
    expert_map = torch.full(
        (num_experts,), -1, dtype=torch.int32, device=experts.device
    )
    expert_map[experts] = torch.arange(
        experts.numel(), dtype=torch.int32, device=experts.device
    )
    return expert_map


def host_bank_from_cpu(
    host: Mapping[str, torch.Tensor],
    experts: Sequence[int],
    num_experts: int,
    device: torch.device,
) -> ExpertBank:
    """A bank over pinned CPU tensors, read in place by `device` (UVA)."""
    ids = torch.tensor(sorted(experts), dtype=torch.long, device=device)
    if device.type == "cpu":
        return ExpertBank(dict(host), expert_map_of(ids, num_experts), dict(host))
    return ExpertBank(
        {name: _accelerator_view(t) for name, t in host.items()},
        expert_map_of(ids, num_experts),
        dict(host),
    )


def split_expert_banks(
    tensors: Mapping[str, torch.Tensor],
    host_experts: Sequence[int],
) -> tuple[ExpertBank, ExpertBank]:
    """Split `[E, ...]` tensors into a GPU bank of the experts not in
    `host_experts` and a pinned host bank of those that are.

    Each bank's tensors are fresh, so dropping the inputs frees the experts
    the GPU bank does not hold.
    """
    first = next(iter(tensors.values()))
    num_experts, device = first.shape[0], first.device
    host_ids = torch.tensor(sorted(host_experts), dtype=torch.long, device=device)
    is_host = torch.zeros(num_experts, dtype=torch.bool, device=device)
    is_host[host_ids] = True
    gpu_ids = torch.nonzero(~is_host).flatten()

    gpu = {name: t.index_select(0, gpu_ids) for name, t in tensors.items()}
    host_cpu = {}
    for name, t in tensors.items():
        shape = (host_ids.numel(), *t.shape[1:])
        if device.type == "cpu":
            cpu = torch.empty(shape, dtype=t.dtype)
        else:
            cpu = empty_pinned(shape, t.dtype)
        cpu.copy_(t.index_select(0, host_ids))
        host_cpu[name] = cpu
    return (
        ExpertBank(gpu, expert_map_of(gpu_ids, num_experts)),
        host_bank_from_cpu(host_cpu, host_experts, num_experts, device),
    )


# ---------------------------------------------------------------------------
# Placement


def load_route_counts(path: str, decode: bool = False) -> dict[int, list[int]]:
    """Per-layer routed-expert selection counts from a
    `moe_route_counts_path` file: of all steps, or with `decode` of decode
    steps only."""
    from vllm.model_executor.layers.fused_moe.route_counts import (
        ROUTE_COUNTS_FORMAT,
    )

    with open(path) as f:
        data = json.load(f)
    if data.get("format") != ROUTE_COUNTS_FORMAT:
        raise ValueError(
            f"{path} is not a routed-expert counts file (format "
            f"{data.get('format')!r}, expected {ROUTE_COUNTS_FORMAT!r})"
        )
    key = "decode_layers" if decode else "layers"
    return {int(layer): list(row) for layer, row in data[key].items()}


def select_host_experts(
    counts: Mapping[int, Sequence[int]], num_host: int, min_gpu: int
) -> dict[int, list[int]]:
    """The `num_host` globally least-selected (layer, expert) pairs, leaving at
    least `min_gpu` experts of every layer on the GPU.

    Raw counts compare across layers because every token selects the same
    number of experts in every layer. Equal counts (above all the zeros of a
    short counting run) are taken round-robin over the layers, an expert of
    each in turn, rather than emptying the lowest layers first; the order is
    deterministic, so every TP rank derives the same placement.
    """
    pairs = sorted(
        (count, position, layer, expert)
        for layer, row in counts.items()
        for position, (count, expert) in enumerate(
            sorted((c, e) for e, c in enumerate(row))
        )
    )
    room = {layer: max(0, len(row) - min_gpu) for layer, row in counts.items()}
    chosen: dict[int, list[int]] = {}
    for _, _, layer, expert in pairs:
        if num_host <= 0:
            break
        if room[layer] > 0:
            chosen.setdefault(layer, []).append(expert)
            room[layer] -= 1
            num_host -= 1
    return {layer: sorted(experts) for layer, experts in sorted(chosen.items())}


def uniform_host_experts(
    layers: Sequence[int], num_experts: int, num_host: int, min_gpu: int
) -> dict[int, list[int]]:
    """Without routing counts: the same number of experts from every layer,
    the highest expert ids, lower layers taking the remainder. Expert ids say
    nothing about routing, so this only serves a first run that counts."""
    if not layers:
        return {}
    per_layer, extra = divmod(num_host, len(layers))
    room = max(0, num_experts - min_gpu)
    plan = {}
    for i, layer in enumerate(sorted(layers)):
        n = min(room, per_layer + (1 if i < extra else 0))
        if n:
            plan[layer] = list(range(num_experts - n, num_experts))
    return plan


def check_route_counts(
    counts: Mapping[int, Sequence[int]],
    moe_layers: Sequence[int],
    num_experts: int,
    path: str,
) -> dict[int, Sequence[int]]:
    """The counts of `moe_layers`, which must all be there with `num_experts`
    entries: a file from another model or another checkpoint layout would
    place experts that do not exist or leave layers out silently."""
    missing = [layer for layer in moe_layers if layer not in counts]
    if missing:
        raise ValueError(
            f"{path} has no counts for MoE layers {missing}: it was not written "
            "by this model"
        )
    wrong = {
        layer: len(counts[layer])
        for layer in moe_layers
        if len(counts[layer]) != num_experts
    }
    if wrong:
        raise ValueError(
            f"{path} counts {wrong} experts for layers {sorted(wrong)}, the "
            f"model has {num_experts}"
        )
    return {layer: counts[layer] for layer in moe_layers}


@functools.cache
def _host_expert_plan(
    path: str | None,
    num_host: int,
    min_gpu: int,
    expert_bytes: int,
    moe_layers: tuple[int, ...],
    num_experts: int,
    decode: bool = False,
) -> dict[int, list[int]]:
    if path is None:
        plan = uniform_host_experts(moe_layers, num_experts, num_host, min_gpu)
        source = "no moe_expert_rankings: the highest expert ids of every layer"
        host_share = None
    else:
        counts = check_route_counts(
            load_route_counts(path, decode=decode), moe_layers, num_experts, path
        )
        zeros = sum(c == 0 for row in counts.values() for c in row)
        if zeros:
            logger.warning(
                "%d of the %d (layer, expert) pairs in %s were never routed%s; "
                "their order among themselves is arbitrary.",
                zeros,
                len(counts) * num_experts,
                path,
                " in decode steps" if decode else "",
            )
        plan = select_host_experts(counts, num_host, min_gpu)
        total = sum(sum(row) for row in counts.values())
        host_share = sum(counts[layer][e] for layer, es in plan.items() for e in es)
        host_share = 100 * host_share / max(total, 1)
        source = f"{path} ({'decode steps' if decode else 'all steps'})"
    placed = sum(len(v) for v in plan.values())
    sizes = [len(v) for v in plan.values()] or [0]
    logger.info(
        "Keeping %d routed experts (%s GiB per GPU) in host memory across %d of "
        "%d MoE layers (%d to %d per layer)%s; placement from %s.",
        placed,
        format_gib(placed * expert_bytes),
        len(plan),
        len(moe_layers),
        min(sizes),
        max(sizes),
        ""
        if host_share is None
        else f"; they took {host_share:.2f}% of the counted selections",
        source,
    )
    if placed < num_host:
        # The GPU would have to hold what was meant to be on the host.
        raise ValueError(
            f"moe_expert_offload_gb asks for {num_host} host-resident experts, "
            f"but moe_expert_min_gpu leaves room for {placed}; lower "
            "moe_expert_offload_gb or moe_expert_min_gpu."
        )
    return plan


def moe_layer_indices() -> tuple[int, ...]:
    """Indices of the target model's decoder layers with routed experts that
    this pipeline stage holds: below `num_hidden_layers` (draft layers such
    as MTP / DSpark follow them), from `first_k_dense_replace` on. The
    per-GPU budget is spread over these only."""
    from vllm.config import get_current_vllm_config
    from vllm.distributed.utils import get_pp_indices

    vllm_config = get_current_vllm_config()
    hf_config = vllm_config.model_config.hf_text_config
    num_layers = hf_config.num_hidden_layers
    first = getattr(hf_config, "first_k_dense_replace", 0) or 0
    pp_size = vllm_config.parallel_config.pipeline_parallel_size
    start, end = 0, num_layers
    if pp_size > 1:
        from vllm.distributed import get_pp_group

        pp_rank = get_pp_group().rank_in_group
        start, end = get_pp_indices(num_layers, pp_rank, pp_size)
    return tuple(range(max(first, start), end))


def _plan_args(
    num_experts: int, expert_bytes: int, mean_expert_bytes: int | None
) -> tuple | None:
    """The arguments of `_host_expert_plan` for the current config, or None
    when experts are not placed per expert."""
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return None
    uva = vllm_config.offload_config.uva
    if uva.moe_expert_offload_gb <= 0:
        return None
    moe_layers = moe_layer_indices()
    budget = int(uva.moe_expert_offload_gb * (1 << 30))
    if mean_expert_bytes is not None:
        excess = expert_bytes - mean_expert_bytes
        budget += excess * num_experts * len(moe_layers)
    num_host = max(0, budget) // expert_bytes
    decode = uva.moe_expert_rank_decode
    if decode is None:
        # Staged prefill steps read the host experts once per layer: only
        # decode-step routing costs interconnect reads per token.
        decode = uva.moe_expert_stage_tokens > 0
    return (
        uva.moe_expert_rankings,
        num_host,
        uva.moe_expert_min_gpu,
        expert_bytes,
        moe_layers,
        num_experts,
        decode,
    )


def plan_host_experts(
    layer_index: int,
    num_experts: int,
    expert_bytes: int,
    mean_expert_bytes: int | None = None,
) -> list[int]:
    """Routed experts of decoder layer `layer_index` that `moe_expert_offload_gb`
    (GiB of experts per GPU) places in host memory, ranked by
    `moe_expert_rankings`; empty when not configured and for draft layers.

    `mean_expert_bytes`: where TP ranks hold experts of different sizes
    (uneven slices), the bytes of an expert averaged over the ranks. The
    budget is then the average over the ranks, and each rank also moves its
    excess over the average to the host, so that every rank keeps the same
    GPU memory for experts (and the KV pool, sized by the fullest GPU, wastes
    none)."""
    args = _plan_args(num_experts, expert_bytes, mean_expert_bytes)
    if args is None or layer_index not in args[4]:
        return []
    plan = _host_expert_plan(*args)
    host = plan.get(layer_index, [])
    if host and max(host) >= num_experts:
        raise ValueError(
            f"{args[0]} ranks expert {max(host)} of layer "
            f"{layer_index}, which has {num_experts} routed experts."
        )
    return host


@functools.cache
def _sized_plan(
    path: str | None,
    budget: int,
    min_gpu: int,
    layer_bytes: tuple[tuple[int, int], ...],
    num_experts: int,
    decode: bool,
) -> dict[int, list[int]]:
    """The least-routed (layer, expert) pairs whose bytes (`layer_bytes`:
    one expert's bytes per layer) fit `budget`, leaving `min_gpu` experts of
    every layer on the GPU; ties as in `select_host_experts`."""
    sizes = dict(layer_bytes)
    if path is None:
        counts = {layer: [0] * num_experts for layer in sizes}
    else:
        counts = check_route_counts(
            load_route_counts(path, decode=decode), list(sizes), num_experts, path
        )
    pairs = sorted(
        (count, position, layer, expert)
        for layer, row in counts.items()
        for position, (count, expert) in enumerate(
            sorted((c, e) for e, c in enumerate(row))
        )
    )
    room = dict.fromkeys(sizes, max(0, num_experts - min_gpu))
    chosen: dict[int, list[int]] = {}
    used = 0
    smallest = min(sizes.values())
    for _, _, layer, expert in pairs:
        if budget - used < smallest:
            break
        if room[layer] > 0 and used + sizes[layer] <= budget:
            chosen.setdefault(layer, []).append(expert)
            room[layer] -= 1
            used += sizes[layer]
    total = sum(sum(row) for row in counts.values())
    share = sum(counts[layer][e] for layer, es in chosen.items() for e in es)
    logger.info(
        "Keeping %d routed experts (%s GiB on this rank) in host memory across "
        "%d MoE layers; they took %.2f%% of the counted selections.",
        sum(len(v) for v in chosen.values()),
        format_gib(used),
        len(chosen),
        100 * share / max(total, 1),
    )
    return {layer: sorted(experts) for layer, experts in chosen.items()}


def plan_host_experts_sized(
    layer_index: int,
    num_experts: int,
    layer_bytes: Mapping[int, int],
    mean_total_bytes: int,
) -> list[int]:
    """`plan_host_experts` for a TP rank whose experts differ in size between
    layers (`layer_bytes`: this rank's bytes of one expert per MoE layer).
    Every rank keeps the same GPU bytes of experts: the host budget is
    `moe_expert_offload_gb` plus this rank's excess over the ranks' mean
    total (`mean_total_bytes`), filled with the least-routed (layer, expert)
    pairs. Ranks with different sizes get different host experts."""
    args = _plan_args(num_experts, max(layer_bytes.values()), None)
    if args is None or layer_index not in args[4]:
        return []
    from vllm.config import get_current_vllm_config

    uva = get_current_vllm_config().offload_config.uva
    own_total = sum(layer_bytes[layer] for layer in args[4]) * num_experts
    budget = int(uva.moe_expert_offload_gb * (1 << 30)) + own_total - mean_total_bytes
    plan = _sized_plan(
        args[0],
        max(0, budget),
        args[2],
        tuple((layer, layer_bytes[layer]) for layer in args[4]),
        num_experts,
        args[6],
    )
    return plan.get(layer_index, [])


@functools.cache
def _balanced_split(
    args: tuple,
    layer_index: int,
    wide_bytes: int,
    narrow_bytes: int,
    num_wide: int,
    num_ranks: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(host experts of a wide rank, of a narrow rank) of one layer: the
    average plan's host bytes of the layer, split so that every rank reads
    the same bytes per token from the host (route counts x expert bytes)."""
    plan = _host_expert_plan(*args)
    path, min_gpu, mean_bytes, num_experts, decode = (
        args[0], args[2], args[3], args[5], args[6]
    )  # fmt: skip
    k = len(plan.get(layer_index, []))
    if path is None:
        counts = [0] * num_experts
    else:
        counts = load_route_counts(path, decode=decode)[layer_index]
    order = sorted(range(num_experts), key=lambda e: (counts[e], e))
    prefix = [0]
    for e in order:
        prefix.append(prefix[-1] + counts[e])
    room = num_experts - min_gpu
    budget = num_ranks * mean_bytes * k
    num_narrow = num_ranks - num_wide
    best = None
    for k_wide in range(0, min(k, room) + 1):
        k_narrow = round((budget - num_wide * wide_bytes * k_wide)
                         / (num_narrow * narrow_bytes))  # fmt: skip
        if not 0 <= k_narrow <= room:
            continue
        gap = abs(wide_bytes * prefix[k_wide] - narrow_bytes * prefix[k_narrow])
        # Without counts every split has zero traffic: keep the bytes even.
        key = (gap, abs(wide_bytes * k_wide - narrow_bytes * k_narrow))
        if best is None or key < best[0]:
            best = (key, k_wide, k_narrow)
    if best is None:
        return tuple(sorted(plan.get(layer_index, []))), tuple(
            sorted(plan.get(layer_index, []))
        )
    _, k_wide, k_narrow = best
    return tuple(sorted(order[:k_wide])), tuple(sorted(order[:k_narrow]))


def plan_host_experts_balanced(
    layer_index: int,
    num_experts: int,
    mean_bytes: int,
    wide_bytes: int,
    narrow_bytes: int,
    num_wide: int,
    num_ranks: int,
    wide: bool,
) -> list[int]:
    """`plan_host_experts` for TP ranks that hold experts of two sizes in a
    layer (`num_wide` ranks of `wide_bytes`, the rest `narrow_bytes`, which
    ranks are wide rotating over the layers). Layers synchronize the ranks,
    so a layer takes as long as its slowest rank: the average plan's host
    bytes of each layer are split so that every rank reads the same bytes
    from the host per token (wide ranks keep more of the layer on the GPU),
    and with the wide ranks rotating, every rank holds the same GPU bytes."""
    args = _plan_args(num_experts, mean_bytes, None)
    if args is None or layer_index not in args[4]:
        return []
    wide_set, narrow_set = _balanced_split(
        args, layer_index, wide_bytes, narrow_bytes, num_wide, num_ranks
    )
    return list(wide_set if wide else narrow_set)


def host_row_heat(
    layer_index: int,
    num_experts: int,
    expert_bytes: int,
    host_experts: Sequence[int],
    mean_expert_bytes: int | None = None,
) -> list[int]:
    """Route counts of the host-bank rows of layer `layer_index` (rows follow
    expert ids, as in BankLayout), from `moe_expert_rankings`; zeros without
    one. For `place_pending_host_memory`."""
    args = _plan_args(num_experts, expert_bytes, mean_expert_bytes)
    order = sorted(host_experts)
    if args is None or args[0] is None:
        return [0] * len(order)
    counts = load_route_counts(args[0], decode=args[6])
    return [counts[layer_index][e] for e in order]


# ---------------------------------------------------------------------------
# Compute


class BankGemm(Protocol):
    """The grouped GEMMs of one expert-weight format, run over one bank.

    Both GEMMs take the block-sorted routing `moe_align_block_size` builds
    from the bank's expert map: `sorted_token_ids` (route rows, padded per
    block), `expert_ids` (bank index per block, -1 for blocks to skip) and
    `num_tokens_post_padded`. They write only the rows of the routes their
    bank holds.
    """

    def block_size_m(self, num_tokens: int, top_k: int, num_experts: int) -> int:
        """Rows per block for `num_tokens` tokens spread over `num_experts`."""
        ...

    def gemm1(
        self,
        bank: ExpertBank,
        a: torch.Tensor,
        out: torch.Tensor,
        routing: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        block_size_m: int,
        topk_weights: torch.Tensor,
        top_k: int,
        mul_topk_weights: bool,
    ) -> None:
        """`out[route] = a[token] @ w13[expert]^T`, out `[M * top_k, N13]`."""
        ...

    def gemm2(
        self,
        bank: ExpertBank,
        a: torch.Tensor,
        out: torch.Tensor,
        routing: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        block_size_m: int,
        topk_weights: torch.Tensor,
        mul_topk_weights: bool,
    ) -> None:
        """`out[route] = a[route] @ w2[expert]^T`, a `[M * top_k, N]`."""
        ...

    def intermediate_size(self, bank: ExpertBank) -> int:
        """N: the per-rank intermediate size the bank's GEMM1 produces per
        shard (half its output when gated)."""
        ...


def fused_moe_banks(
    hidden_states: torch.Tensor,
    banks: Sequence[ExpertBank],
    gemm: BankGemm,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    global_num_experts: int,
    activation: MoEActivation,
    activation_func: Callable[..., None],
    intermediate_cache13: torch.Tensor,
    intermediate_cache2: torch.Tensor,
    apply_router_weight_on_input: bool = False,
    mul_topk_weights_in_gemm2: bool = True,
) -> torch.Tensor:
    """A layer's routed experts held in several banks, before the top-k
    reduction: returns the `[M * topk, K]` per-route outputs.

    Each bank's expert map routes only its own experts to it, so every
    (token, expert) row of the intermediate caches is written by exactly one
    bank's GEMMs, and one activation covers them all. A bank no token routes
    to gets no blocks, and its GEMMs read none of its weights.
    """
    M, K = hidden_states.size()
    topk = topk_ids.size(1)
    N = gemm.intermediate_size(banks[0])
    w13_num_shards = 2 if activation.is_gated else 1
    assert hidden_states.is_contiguous()
    assert topk_weights.dtype == torch.float32

    cache1 = _resize_cache(intermediate_cache13, (M * topk, w13_num_shards * N))
    cache2 = _resize_cache(intermediate_cache2, (M * topk, N))
    cache3 = _resize_cache(intermediate_cache13, (M * topk, K))

    # Tokens per expert do not depend on how the experts are banked: every
    # bank takes the block size the whole layer would, which also keeps small
    # steps bitwise equal to the one-bank kernel.
    block_size_m = gemm.block_size_m(M, topk, global_num_experts)
    blocks = []
    for bank in banks:
        routing = moe_align_block_size(
            topk_ids,
            block_size_m,
            global_num_experts,
            bank.expert_map,
            ignore_invalid_experts=True,
        )
        blocks.append((block_size_m, routing))
        gemm.gemm1(
            bank,
            hidden_states,
            cache1,
            routing,
            block_size_m,
            topk_weights,
            topk,
            mul_topk_weights=apply_router_weight_on_input,
        )

    activation_func(
        activation, cache2, cache1.view(-1, w13_num_shards * N), topk_ids=topk_ids
    )

    for bank, (block_size_m, routing) in zip(banks, blocks):
        gemm.gemm2(
            bank,
            cache2,
            cache3,
            routing,
            block_size_m,
            topk_weights,
            mul_topk_weights=mul_topk_weights_in_gemm2
            and not apply_router_weight_on_input,
        )
    return cache3


@dataclass
class BankLayout:
    """Where each of a layer's routed experts lives while its weights load:
    the bank and the index in it."""

    host_experts: list[int]
    num_experts: int
    gpu_index: list[int] = field(init=False)
    host_index: list[int] = field(init=False)

    def __post_init__(self) -> None:
        host = set(self.host_experts)
        self.gpu_index = [-1] * self.num_experts
        self.host_index = [-1] * self.num_experts
        g = h = 0
        for e in range(self.num_experts):
            if e in host:
                self.host_index[e] = h
                h += 1
            else:
                self.gpu_index[e] = g
                g += 1

    @property
    def num_gpu(self) -> int:
        return self.num_experts - len(self.host_experts)

    @property
    def num_host(self) -> int:
        return len(self.host_experts)

    @property
    def gpu_experts(self) -> list[int]:
        return [e for e in range(self.num_experts) if self.gpu_index[e] >= 0]
