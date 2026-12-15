# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 on Ampere datacenter GPUs (A100, SM80).

The stock DeepSeek-V4.1 path needs kernels that A100 lacks: FlashMLA and
DeepGEMM build for SM90 and SM100 only, and Triton cannot convert to or from
FP8 E4M3 below SM89. This package replaces each of them with a CuTe DSL kernel
that runs on SM80, keeping the stock model, scheduler and cache layout around
them:

* the KV caches keep DeepSeek's V4.1 records -- the 528-byte MXFP8
  sliding-window record and the 288-byte NVFP4 compressed record -- and the
  68-byte MXFP4 index keys, as on SM100;
* every FP8 and FP4 value is decoded with integer operations into BF16, where
  it is exact, and multiplied on BF16 tensor cores (`mma.sync`) with FP32
  accumulation; quantizers round to nearest even exactly as the hardware
  conversions of SM100 would.

The modules:

| Module | Contents |
| --- | --- |
| `attention.py` | The attention layer, its compressor and its metadata backends |
| `indexer.py` | The indexer: MXFP4 queries and keys, its op (logits, top-k) |
| `indexer_metadata.py` | The indexer metadata builder (no DeepGEMM schedule) |
| `sparse_mla.py` | The sparse MLA kernels |
| `mqa_logits.py` | The indexer logits kernel |
| `topk.py` | The indexer's decode top-k and candidate-block selection |
| `quantize.py` | The FP4 quantizers (queries, index keys, compressed records) |
| `mhc.py` | The mHC layer boundary: post-mix, collapse + RMSNorm, coefficients |
| `all_reduce.py` | The boundaries' two-shot Lamport all-reduce |
| `all_gather.py` | The Lamport all-gather (indexer rows; logits and Engram columns) |
| `columns.py` | The logits and Engram gathers along the last dimension |
| `codecs.py` | Device helpers: FP8/FP4 decoding and encoding, raw loads/stores |

Each kernel is specified by a PyTorch function of
`tests/models/deepseek_v41/nvidia/specialized_decode/ampere/reference.py`,
which the docstrings call `reference.<function>`.

This module holds only the platform predicate, the index K cache choice and
a table helper, so that shared DeepSeek-V4.1 code can ask for the Ampere path
without importing CuTe DSL.
"""

from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )
    from vllm.distributed.parallel_state import GroupCoordinator

# Compute capability of the GPUs this package targets: A100 and A800 (SM80).
# Their 164 KB of shared memory per SM sizes the attention kernel's tiles;
# other SM8x parts have less.
AMPERE_CAPABILITY = 80


def is_ampere() -> bool:
    """Whether the current device runs DeepSeek-V4.1 through this package."""
    if not current_platform.is_cuda():
        return False
    capability = current_platform.get_device_capability()
    return capability is not None and capability.to_int() == AMPERE_CAPABILITY


# Whether every rank of the TP group has P2P access to every other, once
# asked (VLLM_DSV41_AMPERE_PCIE_PEERS).
_pcie_peers: bool | None = None


def tp_peer_collectives(group: "GroupCoordinator") -> bool:
    """Whether the TP group's GPUs can run the peer-mapped collectives
    (`all_reduce.py`, `all_gather.py`): where vLLM's custom all-reduce runs on
    fully NVLink-connected GPUs, or, with `VLLM_DSV41_AMPERE_PCIE_PEERS=1`,
    where every rank has P2P access to every other over any link.

    vLLM's custom all-reduce turns itself off on more than two GPUs that are
    not all NVLink-connected, for speed: its one-shot reads would cross PCIe.
    The Lamport kernels only store to peers and poll their own memory, so
    they stay correct over PCIe P2P; whether they beat NCCL there is a
    measurement. Collective over the TP group the first time the opt-in
    is consulted."""
    global _pcie_peers
    import vllm.envs as envs

    comm = cast("CudaCommunicator", group.device_communicator).ca_comm
    if comm is not None and not comm.disabled and comm.fully_connected:
        return True
    if not envs.VLLM_DSV41_AMPERE_PCIE_PEERS or group.world_size < 2:
        return False
    if _pcie_peers is None:
        # Not vLLM's P2P check: it is cached in a file across boots, and this
        # host has dropped P2P writes before (IOMMU translation). The Lamport
        # kernels spin until stores arrive, so test the stores themselves.
        _pcie_peers = _peer_stores_arrive(group)
        from vllm.logger import init_logger

        init_logger(__name__).info(
            "DSV4.1 SM80: peer-mapped collectives over PCIe P2P %s.",
            "enabled"
            if _pcie_peers
            else "off: stores to a peer did not arrive (NCCL instead)",
        )
    return _pcie_peers


def _peer_stores_arrive(group: "GroupCoordinator", words: int = 1 << 20) -> bool:
    """Whether kernel stores from every rank into every peer's symmetric
    memory, the mapping the Lamport kernels write through, arrive intact.
    Collective over the TP group; every rank returns the same answer."""
    import torch.distributed._symmetric_memory as symm_mem

    world, rank = group.world_size, group.rank_in_group
    indices: list[int | None] = [None] * world
    torch.distributed.all_gather_object(
        indices, group.device.index, group=group.cpu_group
    )

    def agree(ok: bool) -> bool:
        flag = torch.tensor([int(ok)])
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
        return bool(flag.item())

    access = all(
        torch.cuda.can_device_access_peer(group.device.index, indices[peer])
        for peer in range(world)
        if peer != rank
    )
    if not agree(access):
        return False
    buffer = symm_mem.empty(world * words, dtype=torch.int32, device=group.device)
    buffer.fill_(-1)
    handle = symm_mem.rendezvous(buffer, group.device_group)
    torch.accelerator.synchronize()
    torch.distributed.barrier(group=group.cpu_group)

    def pattern(source: int) -> torch.Tensor:
        values = torch.arange(words, dtype=torch.int32, device=group.device)
        return values * 7919 + source

    mine = pattern(rank)
    for peer in range(world):
        if peer != rank:
            remote = handle.get_buffer(peer, (world * words,), torch.int32)
            # An elementwise kernel: SM stores over the link, as the
            # collectives issue them (a copy could use the copy engine).
            torch.add(mine, 0, out=remote[rank * words : (rank + 1) * words])
    torch.accelerator.synchronize()
    torch.distributed.barrier(group=group.cpu_group)
    ok = all(
        torch.equal(buffer[peer * words : (peer + 1) * words], pattern(peer))
        for peer in range(world)
        if peer != rank
    )
    return agree(ok)


def indexer_uses_fp4(vllm_config: VllmConfig) -> bool:
    """The index K cache on SM80: always MXFP4, the only one its kernels
    write and score. An explicit FP8 request is rejected."""
    kv_dtype = vllm_config.attention_config.resolve_indexer_kv_dtype("mxfp4")
    if kv_dtype != "mxfp4":
        raise ValueError(
            "DeepSeek-V4.1 on SM80 scores the MXFP4 indexer cache only; "
            f"got indexer_kv_dtype={kv_dtype!r}."
        )
    return True


def rope_table_f32(rotary_emb: nn.Module) -> torch.Tensor:
    """The RoPE (cos, sin) table `[positions, 64]` in FP32, which the
    kernels read; a table of another dtype is converted once."""
    table = rotary_emb.cos_sin_cache
    assert isinstance(table, torch.Tensor)
    if table.dtype == torch.float32:
        return table
    converted = getattr(rotary_emb, "_ampere_cos_sin_f32", None)
    if converted is None:
        converted = table.float()
        rotary_emb._ampere_cos_sin_f32 = converted
    return converted
