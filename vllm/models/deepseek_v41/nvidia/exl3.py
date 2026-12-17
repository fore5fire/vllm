# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 with EXL3 (trellis) routed experts on NVIDIA GPUs.

Checkpoints whose `quantization_config.quant_method` is `exl3` keep every
non-routed tensor in DeepSeek's FP8 / BF16 format
(`quantization_config.non_routed_quantization`) and store each routed expert
matrix (w1, w2, w3) as ExLlamaV3 tensors: `trellis` int16
`[in / 16, out / 16, 16 K]`, `suh` fp16 `[in]`, `svh` fp16 `[out]` and a
scalar marker naming the codebook (`mul1` for the decoder's experts, `mcg` for
the DSpark drafter's). The weight is

    W^T = diag(suh) H W_hat H diag(svh)

with `W_hat` the trellis decode and `H` the normalised 128 x 128 Hadamard
applied blockwise, so one expert computes
`Had128(Had128(x * suh) @ W_hat) * svh`. The GEMMs run on the `exl3_moe`
extension (an EXL3 build of Marlin's MoE template, from
/root/dsv41/exl3-kernel; its `build/lib` and the repository must be on
PYTHONPATH).

Tensor parallelism: the Hadamard blocks make 128 the smallest unit the
intermediate dimension can be cut at. DeepSeek-V4.1-Flash's 2304 is 18 blocks,
which TP4 cannot split evenly, so each rank takes whole blocks: the first
`18 % tp` ranks one more (5/5/4/4 at TP4, 9/9 at TP2). w1/w3 are sliced along
their output, w2 along its input; the down projections' partial sums are
reduced by the layer's all-reduce as usual. Every rank keeps all experts.

Routed experts may be split between GPU and pinned host memory
(`moe_expert_offload_gb`, expert_banks.py). A bank holds trellis words and
`svh` of its experts; `suh` of all experts stays in GPU memory (0.3 GiB per
GPU for the 40 layers at TP4), so the per-slot input transforms run once per
layer and only the two GEMMs run per bank.
"""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Any

import regex as re
import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.expert_banks import (
    BankLayout,
    ExpertBank,
    HostStaging,
    empty_pinned,
    expert_map_of,
    host_bank_from_cpu,
    host_numa_node,
    host_row_heat,
    place_pending_host_memory,
    plan_host_experts,
    plan_host_experts_balanced,
    plan_host_experts_sized,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_align_banks import (
    ALIGN_MAX_SLOTS,
    align_two_banks,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.utils import set_weight_attrs

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
        SharedExperts,
    )

logger = init_logger(__name__)

# Codebook ids of the exl3_moe extension, by checkpoint marker name.
CODEBOOKS = {"mcg": 1, "mul1": 2}
# The Hadamard block of the EXL3 rotation, and the trellis tile edge.
HAD_BLOCK = 128
TILE = 16
# Prefill steps run the experts this many tokens at a time: every (token,
# expert) slot has its own transformed input row, 2 x 6 x 5120 fp16 per token
# for gate and up (120 KiB), which a whole 8K-token step would hold at once.
CHUNK_TOKENS = 2048
# Out of `ExpertBank.tensors`: the stacked trellis of w1 | w3 and of w2, and
# their output scales.
BANK_TENSORS = ("w13", "w2", "svh13", "svh2")

_EXPERTS_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.ffn\.experts(?:\.|$)")


@functools.cache
def _ops():
    try:
        import exl3_moe.ops as ops
    except ImportError as e:
        raise ImportError(
            "EXL3 routed experts need the exl3_moe extension: put the kernel "
            "repository and its build/lib on PYTHONPATH."
        ) from e
    return ops


@functools.cache
def _checkpoint_files() -> tuple[str, ...]:
    import glob
    import os

    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None:
        return ()
    model = config.model_config.model
    return tuple(sorted(glob.glob(os.path.join(model, "*.safetensors"))))


def intermediate_blocks(
    intermediate: int, tp_size: int, tp_rank: int, layer_index: int = 0
) -> range:
    """The 128-wide blocks of the intermediate dimension TP rank `tp_rank`
    holds in layer `layer_index`: whole blocks, `blocks % tp_size` ranks one
    more, which ranks rotating with the layer so that each holds the same
    share over the model, or as VLLM_EXL3_WIDE_LOW_RANK_LAYERS fixes them."""
    if intermediate % HAD_BLOCK:
        raise ValueError(
            f"EXL3 experts need an intermediate size divisible by {HAD_BLOCK}, "
            f"got {intermediate}"
        )
    blocks = intermediate // HAD_BLOCK
    if blocks < tp_size:
        raise ValueError(f"{blocks} Hadamard blocks cannot be split over TP={tp_size}")
    base, extra = divmod(blocks, tp_size)
    low_layers = _wide_low_rank_layers()
    if low_layers is not None:
        first = 0 if layer_index in low_layers else tp_size - extra
    else:
        first = layer_index * extra % tp_size
    widths = [base + ((r - first) % tp_size < extra) for r in range(tp_size)]
    start = sum(widths[:tp_rank])
    return range(start, start + widths[tp_rank])


@functools.cache
def _host_experts_index() -> tuple[str, dict[str, str]] | None:
    """(directory, tensor -> file) of VLLM_EXL3_HOST_EXPERTS_DIR, or None."""
    import json

    directory = envs.VLLM_EXL3_HOST_EXPERTS_DIR
    if not directory:
        return None
    with open(os.path.join(directory, "model.safetensors.index.json")) as f:
        return directory, json.load(f)["weight_map"]


class _HostExperts:
    """The host-resident experts of one layer read from
    VLLM_EXL3_HOST_EXPERTS_DIR instead of the model's checkpoint. They must
    share one K and one codebook per layer: they form one bank, which one
    kernel instance reads."""

    def __init__(self, layer: int, experts: list[int]):
        index = _host_experts_index()
        assert index is not None
        self.directory, self.weight_map = index
        self.layer = layer
        self.experts = experts
        self._files: dict[str, Any] = {}
        ks, cbs = set(), set()
        for e in experts:
            for w in ("w1", "w3", "w2"):
                p = f"layers.{layer}.ffn.experts.{e}.{w}."
                ks.add(self._slice(p + "trellis").get_shape()[-1] // TILE)
                cbs.update(c for c in CODEBOOKS if p + c in self.weight_map)
        if len(ks) != 1 or len(cbs) != 1:
            raise ValueError(
                f"{self.directory}: layer {layer} host experts need one K and one "
                f"codebook, found K {sorted(ks)} codebooks {sorted(cbs)}"
            )
        self.bits = ks.pop()
        self.codebook = cbs.pop()

    def _slice(self, name: str):
        from safetensors import safe_open

        if name not in self.weight_map:
            raise KeyError(f"{self.directory} has no {name}")
        f = self.weight_map[name]
        if f not in self._files:
            self._files[f] = safe_open(
                os.path.join(self.directory, f), framework="pt", device="cpu"
            )
        return self._files[f].get_slice(name)

    def load(self, method: Exl3MoEMethod, layer: torch.nn.Module) -> None:
        """Fill the host bank tensors and the GPU `suh` rows of these experts
        with this rank's slices."""
        layout, host = method._layout, method._host.tensors
        assert layout is not None
        i0, i1 = method.inter_start, method.inter_start + method.inter
        t0, t1 = i0 // TILE, i1 // TILE
        n = t1 - t0
        for e in self.experts:
            h = layout.host_index[e]
            p = f"layers.{self.layer}.ffn.experts.{e}."
            for slab, w in ((0, "w1"), (1, "w3")):
                host["w13_trellis"][h, :, slab * n : (slab + 1) * n].copy_(
                    self._slice(p + w + ".trellis")[:, t0:t1]
                )
                host["w13_svh"][h, slab * method.inter : (slab + 1) * method.inter].copy_(
                    self._slice(p + w + ".svh")[i0:i1]
                )
                layer.w13_suh.data[e, slab].copy_(self._slice(p + w + ".suh")[:])
            host["w2_trellis"][h].copy_(self._slice(p + "w2.trellis")[t0:t1])
            host["w2_svh"][h].copy_(self._slice(p + "w2.svh")[:])
            layer.w2_suh.data[e].copy_(self._slice(p + "w2.suh")[i0:i1])
        self._files.clear()


@functools.cache
def _wide_low_rank_layers() -> frozenset[int] | None:
    """VLLM_EXL3_WIDE_LOW_RANK_LAYERS as a set, None when unset.

    Where the TP ranks read host memory at different rates (on the 4x A100
    box the ranks whose host experts sit on the other socket's memory read
    them ~35% slower), fixing which ranks are wide moves host bytes off the
    slow ones at the same GPU memory: a rank holds the same GPU bytes of
    experts either way, so narrow slices leave it fewer host bytes."""
    spec = envs.VLLM_EXL3_WIDE_LOW_RANK_LAYERS
    if not spec.strip():
        return None
    return frozenset(int(x) for x in spec.split(",") if x.strip())


class Exl3MoEMethod(FusedMoEMethodBase):
    """EXL3 routed experts of one MoE layer (module docstring)."""

    def __init__(self, moe: FusedMoEConfig, codebook: str):
        super().__init__(moe)
        if codebook not in CODEBOOKS:
            raise ValueError(f"unknown EXL3 codebook {codebook!r}")
        self.codebook = codebook
        self.banks: list[ExpertBank] = []
        self._layout: BankLayout | None = None
        self._host = HostStaging()
        # Read now: the vLLM config context is not guaranteed after loading.
        self.stage_tokens = (
            get_current_vllm_config().offload_config.uva.moe_expert_stage_tokens
        )
        # Whether this layer's prefill steps run every token (_HostBankStager).
        config = get_current_vllm_config().model_config.hf_text_config
        sources = getattr(config, "kv_source_layer_ids", None)
        self.last_full_layer = (
            max(sources) if sources and getattr(config, "sliding_window", None)
            else None
        )  # fmt: skip

    # ------------------------------------------------------------------ weights

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        moe = self.moe
        parallel = moe.moe_parallel_config
        if parallel.use_ep or num_experts != moe.num_experts:
            raise ValueError("EXL3 routed experts do not support expert parallelism")
        if moe.has_bias:
            raise ValueError("EXL3 routed experts do not support expert bias")
        if hidden_size % HAD_BLOCK:
            raise ValueError(f"EXL3 experts need hidden % {HAD_BLOCK} == 0")
        from vllm.model_executor.models.utils import extract_layer_index

        layer_index = extract_layer_index(layer.layer_name)
        self.layer_index = layer_index
        self.full_steps = (
            self.last_full_layer is None or layer_index <= self.last_full_layer
        )
        blocks = intermediate_blocks(
            moe.intermediate_size, parallel.tp_size, parallel.tp_rank, layer_index
        )
        self.inter = len(blocks) * HAD_BLOCK
        self.inter_start = blocks.start * HAD_BLOCK
        self.hidden = hidden_size
        self.num_experts = num_experts
        layer.exl3_inter = self.inter

        h_tiles, i_tiles = hidden_size // TILE, self.inter // TILE
        words = 3 * TILE  # K = 3: 48 int16 per 16 x 16 tile
        shapes = {
            "w13_trellis": ((h_tiles, 2 * i_tiles, words), torch.int16),
            "w2_trellis": ((i_tiles, h_tiles, words), torch.int16),
            "w13_svh": ((2 * self.inter,), torch.float16),
            "w2_svh": ((hidden_size,), torch.float16),
        }
        expert_bytes = sum(
            torch.Size(s).numel() * torch.empty((), dtype=d).element_size()
            for s, d in shapes.values()
        )
        # Bytes per 128-block of intermediate (the scales of w2's output
        # do not scale with it).
        fixed = hidden_size * 2
        per_block = (expert_bytes - fixed) // (self.inter // HAD_BLOCK)
        num_blocks, num_ranks = moe.intermediate_size // HAD_BLOCK, parallel.tp_size
        base, num_wide = divmod(num_blocks, num_ranks)
        if num_wide == 0:
            host_experts = plan_host_experts(layer_index, num_experts, expert_bytes)
        elif _wide_low_rank_layers() is not None:
            from vllm.model_executor.layers.fused_moe.expert_banks import (
                moe_layer_indices,
            )

            layers = moe_layer_indices()

            def rank_bytes(rank: int, layer: int) -> int:
                n = len(intermediate_blocks(
                    moe.intermediate_size, num_ranks, rank, layer
                ))  # fmt: skip
                return fixed + per_block * n

            host_experts = plan_host_experts_sized(
                layer_index,
                num_experts,
                {layer: rank_bytes(parallel.tp_rank, layer) for layer in layers},
                round(
                    sum(rank_bytes(r, layer) for r in range(num_ranks) for layer in layers)
                    * num_experts / num_ranks
                ),
            )
        else:
            host_experts = plan_host_experts_balanced(
                layer_index,
                num_experts,
                mean_bytes=round(fixed + per_block * num_blocks / num_ranks),
                wide_bytes=fixed + per_block * (base + 1),
                narrow_bytes=fixed + per_block * base,
                num_wide=num_wide,
                num_ranks=num_ranks,
                wide=self.inter // HAD_BLOCK > base,
            )
        layout = BankLayout(host_experts, num_experts)
        heat = host_row_heat(layer_index, num_experts, expert_bytes, host_experts)
        self._layout = layout
        device = torch.get_default_device()
        # Placement above uses the model's own expert size, so another host
        # copy keeps the same host experts.
        self._host_src = (
            _HostExperts(layer_index, sorted(host_experts))
            if layout.num_host and _host_experts_index() is not None
            else None
        )
        host_shapes = dict(shapes)
        if self._host_src is not None:
            hw = self._host_src.bits * TILE
            host_shapes["w13_trellis"] = ((h_tiles, 2 * i_tiles, hw), torch.int16)
            host_shapes["w2_trellis"] = ((i_tiles, h_tiles, hw), torch.int16)

        for name, (shape, dtype) in shapes.items():
            param = torch.nn.Parameter(
                torch.zeros((layout.num_gpu, *shape), dtype=dtype, device=device),
                requires_grad=False,
            )
            layer.register_parameter(name, param)
            set_weight_attrs(param, {"weight_loader": self._loader(name)})
            if layout.num_host and device.type != "meta":
                # Loaded in place (every byte is written): the kernel reads
                # the checkpoint layout.
                host = empty_pinned(
                    (layout.num_host, *host_shapes[name][0]), dtype, heat
                )
                self._host.tensors[name] = host
        # Every expert's input scales stay on the GPU (module docstring).
        for name, shape in (
            ("w13_suh", (num_experts, 2, hidden_size)),
            ("w2_suh", (num_experts, self.inter)),
        ):
            param = torch.nn.Parameter(
                torch.zeros(shape, dtype=torch.float16, device=device),
                requires_grad=False,
            )
            layer.register_parameter(name, param)
            set_weight_attrs(param, {"weight_loader": self._loader(name)})
        # The codebook markers: checked while loading, nothing to keep.
        for w in ("w13", "w2"):
            name = f"{w}_{self.codebook}"
            param = torch.nn.Parameter(
                torch.zeros(num_experts, dtype=torch.int32), requires_grad=False
            )
            layer.register_parameter(name, param)
            set_weight_attrs(param, {"weight_loader": self._loader(name)})

    def _loader(self, name: str):
        """The weight loader of parameter `name`: places this rank's slice of
        a checkpoint tensor of one expert matrix."""
        kind = name.split("_", 1)[1]

        def load(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int,
            return_success: bool = False,
        ):
            slab = {"w1": 0, "w3": 1, "w2": None}[shard_id]
            i0, i1 = self.inter_start, self.inter_start + self.inter
            if kind in CODEBOOKS:
                return True if return_success else None
            if kind == "suh":
                if (
                    self._host_src is not None
                    and self._layout is not None
                    and self._layout.host_index[expert_id] >= 0
                ):
                    return True if return_success else None
                if slab is None:
                    param.data[expert_id].copy_(loaded_weight[i0:i1])
                else:
                    param.data[expert_id, slab].copy_(loaded_weight)
                return True if return_success else None
            assert self._layout is not None
            # The first weight of the model: every layer's host bank exists.
            place_pending_host_memory(_checkpoint_files(), host_numa_node())
            if loaded_weight.dim() > 3 or not 0 <= expert_id < self._layout.num_experts:
                raise ValueError(
                    f"{weight_name}: EXL3 experts load one expert at a time"
                )
            index = self._layout.gpu_index[expert_id]
            target = param.data
            if index < 0:
                if self._host_src is not None:
                    return True if return_success else None
                index = self._layout.host_index[expert_id]
                target = self._host.get(name)
            if kind == "trellis":
                t0, t1 = i0 // TILE, i1 // TILE
                if slab is None:
                    target[index].copy_(loaded_weight[t0:t1])
                else:
                    n = t1 - t0
                    target[index, :, slab * n : (slab + 1) * n].copy_(
                        loaded_weight[:, t0:t1]
                    )
            elif kind == "svh":
                if slab is None:
                    target[index].copy_(loaded_weight)
                else:
                    target[index, slab * self.inter : (slab + 1) * self.inter].copy_(
                        loaded_weight[i0:i1]
                    )
            else:
                raise ValueError(f"unexpected EXL3 tensor {weight_name}")
            return True if return_success else None

        return load

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The kernel and captured CUDA graphs keep reading the first banks.
        self._host.check_loading()
        ops = _ops()
        device = layer.w13_trellis.device
        # Per-device split-k workspace: before any CUDA-graph capture.
        ops._C.moe_init_device(device.index)
        layout = self._layout
        assert layout is not None

        def bank_tensors(src: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            # The kernel reads K = 3 (and K = 2) trellis tiles as stored:
            # int32 views.
            w13, w2 = src["w13_trellis"], src["w2_trellis"]
            e = w13.shape[0]
            return {
                "w13": w13.view(torch.int32).view(
                    e, w13.shape[1], w13.shape[2] // 4, 4, w13.shape[3] // 2
                ),
                "w2": w2.view(torch.int32).view(
                    e, w2.shape[1], w2.shape[2] // 4, 4, w2.shape[3] // 2
                ),
                "svh13": src["w13_svh"],
                "svh2": src["w2_svh"],
            }

        gpu_ids = torch.tensor(layout.gpu_experts, dtype=torch.long, device=device)
        params = {n: getattr(layer, n).data for n in self._param_names()}
        self.banks = [
            ExpertBank(bank_tensors(params), expert_map_of(gpu_ids, layout.num_experts))
        ]
        if layout.num_host:
            if self._host_src is not None:
                self._host_src.load(self, layer)
            host = bank_tensors(self._host.tensors)
            bank = host_bank_from_cpu(
                host, layout.host_experts, layout.num_experts, device
            )
            if self._host_src is not None:
                bank.codebook = CODEBOOKS[self._host_src.codebook]
                logger.info_once(
                    "EXL3 host experts from %s: K=%d, %s",
                    self._host_src.directory,
                    self._host_src.bits,
                    self._host_src.codebook,
                )
                self._host_src = None
            self.banks.append(bank)
        self._host.release(free=False)
        if len(self.banks) > 1:
            layer.expert_banks = tuple(self.banks)
            _stager.order.append(self)
        self.suh13 = layer.w13_suh.data
        self.suh2 = layer.w2_suh.data
        self.codebook_id = CODEBOOKS[self.codebook]
        self.swiglu_limit = float(
            getattr(layer, "swiglu_limit", None)
            or getattr(
                get_current_vllm_config().model_config.hf_text_config,
                "swiglu_limit",
                0.0,
            )
            or 0.0
        )

    @staticmethod
    def _param_names() -> tuple[str, ...]:
        return ("w13_trellis", "w2_trellis", "w13_svh", "w2_svh")

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        return None

    # ------------------------------------------------------------------ compute

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if shared_experts is not None:
            from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
                SharedExpertsOrder,
            )

            # Runs only shared experts configured to overlap inside the kernel.
            shared_experts(
                shared_experts_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
            )
        out = torch.empty_like(x)
        banks = self.banks
        if (
            len(banks) > 1
            and self.stage_tokens
            and x.shape[0] >= self.stage_tokens
            # A capture would bake in one step's copy.
            and not torch.cuda.is_current_stream_capturing()
        ):
            _stager.ensure_slots(x.device)
            if _stager.enabled() and _stager.fits(self):
                banks = [banks[0], _stager.staged(self)]
        for start in range(0, x.shape[0], CHUNK_TOKENS):
            end = min(start + CHUNK_TOKENS, x.shape[0])
            exl3_moe_banks(
                x[start:end],
                banks,
                self.suh13,
                self.suh2,
                topk_weights[start:end],
                topk_ids[start:end],
                self.num_experts,
                self.codebook_id,
                self.swiglu_limit,
                out[start:end],
            )
        return out


class _HostBankStager:
    """GPU copies of host banks for large (prefill) steps.

    A UVA read of a host bank costs interconnect bytes for every expert block
    that reads it, once per CHUNK_TOKENS sub-chunk, and the reading kernel holds
    SMs while it waits, which slows the GPU bank's kernel beside it. One bulk
    copy per layer per step serves every sub-chunk from GPU memory.

    The copies go to two persistent slots sized for the largest host bank of
    this rank, allocated by the first large step (the memory profiling run), so
    the KV cache is sized around them as resident memory. Layers alternate
    slots; with prefetch, the next host-bank layer's copy runs on a copy stream
    into the other slot while this layer computes.

    The slots are sized for the layers that see prefill-sized steps. Past
    the last KV source layer the decoder runs eager prefill steps on each
    request's last sliding_window tokens only (bounded replay), below
    `stage_tokens`; a larger host bank there reads in place if it ever gets
    a large step.
    """

    def __init__(self) -> None:
        self.order: list[Exl3MoEMethod] = []
        self._stream: torch.cuda.Stream | None = None
        self._slots: list[torch.Tensor] = []
        self._slot = 0
        # (method, bank, ready event) of the copy issued ahead.
        self._next: tuple[Exl3MoEMethod, ExpertBank, torch.cuda.Event] | None = None

    @staticmethod
    def enabled() -> bool:
        # VLLM_EXL3_STAGE_SWITCH=PATH: stage only while PATH exists, to compare
        # both paths on one server (the slots are allocated either way).
        path = envs.VLLM_EXL3_STAGE_SWITCH
        return not path or os.path.exists(path)

    @staticmethod
    def prefetch() -> bool:
        path = envs.VLLM_EXL3_STAGE_SWITCH
        if path:
            return os.path.exists(path + ".prefetch")
        return envs.VLLM_EXL3_STAGE_PREFETCH

    @staticmethod
    def _layout(method: Exl3MoEMethod) -> list[tuple[str, int, int]]:
        """(name, offset, bytes) of a host bank's tensors in a slot."""
        out, off = [], 0
        for name, t in method.banks[1].tensors.items():
            n = t.numel() * t.element_size()
            out.append((name, off, n))
            off += (n + 255) // 256 * 256
        return out

    @staticmethod
    def _bytes(method: Exl3MoEMethod) -> int:
        lay = _HostBankStager._layout(method)
        return lay[-1][1] + lay[-1][2]

    def fits(self, method: Exl3MoEMethod) -> bool:
        return bool(self._slots) and self._bytes(method) <= self._slots[0].numel()

    def ensure_slots(self, device: torch.device) -> None:
        if self._slots:
            return
        size = max(
            (self._bytes(m) for m in self.order if m.full_steps),
            default=0,
        )
        self._slots = [
            torch.empty(size, dtype=torch.uint8, device=device) for _ in range(2)
        ]
        logger.info(
            "EXL3 host-bank staging: 2 slots of %.2f GiB", size / 2**30
        )

    def _copy(self, method: Exl3MoEMethod, slot: torch.Tensor) -> ExpertBank:
        bank = method.banks[1]
        assert bank.host is not None
        tensors = {}
        for name, off, n in self._layout(method):
            t = bank.tensors[name]
            view = slot[off : off + n].view(t.dtype).view(t.shape)
            view.copy_(bank.host[name], non_blocking=True)
            tensors[name] = view
        return ExpertBank(tensors, bank.expert_map, codebook=bank.codebook)

    def staged(self, method: Exl3MoEMethod) -> ExpertBank:
        cur = torch.cuda.current_stream()
        pending, self._next = self._next, None
        if pending is not None and pending[0] is method:
            _, bank, ready = pending
            cur.wait_event(ready)
        else:
            if pending is not None:
                # A copy issued ahead for another layer may still be writing.
                cur.wait_event(pending[2])
            # The slot's last reader is earlier on this stream.
            self._slot ^= 1
            bank = self._copy(method, self._slots[self._slot])
        if self.prefetch():
            i = self.order.index(method) + 1
            if i < len(self.order) and self.fits(self.order[i]):
                if self._stream is None:
                    self._stream = torch.cuda.Stream()
                # The other slot was read by the previous layer, all of whose
                # kernels are already on this stream.
                free = torch.cuda.Event()
                free.record(cur)
                self._slot ^= 1
                with torch.cuda.stream(self._stream):
                    self._stream.wait_event(free)
                    nbank = self._copy(self.order[i], self._slots[self._slot])
                    ready = torch.cuda.Event()
                    ready.record(self._stream)
                self._next = (self.order[i], nbank, ready)
        return bank


_stager = _HostBankStager()
_bank_stream: torch.cuda.Stream | None = None


def _run_banks(banks, routings, gemm) -> None:
    """`gemm(bank, routing, scratch)` for every bank. With a host bank, its
    GEMM runs on a stream of its own next to the GPU bank's: the host bank is
    bound by interconnect reads and leaves the SMs mostly idle, so the GPU
    bank's compute hides under it. The two launches write disjoint rows and
    use the kernel's two scratch sets."""
    global _bank_stream
    if len(banks) == 1 or not envs.VLLM_EXL3_OVERLAP_BANKS:
        for bank, routing in zip(banks, routings):
            gemm(bank, routing, 0)
        return
    assert len(banks) == 2
    if _bank_stream is None:
        _bank_stream = torch.cuda.Stream()
    cur = torch.cuda.current_stream()
    _bank_stream.wait_stream(cur)
    with torch.cuda.stream(_bank_stream):
        gemm(banks[1], routings[1], 1)
    gemm(banks[0], routings[0], 0)
    cur.wait_stream(_bank_stream)


def exl3_moe_banks(
    x: torch.Tensor,
    banks: list[ExpertBank],
    suh13: torch.Tensor,
    suh2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    codebook: int,
    swiglu_limit: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """One layer's EXL3 routed experts over `banks` (expert_banks.py), into
    `out` `[T, H]` (router-weighted sum over each token's routes).

    The input transforms read every expert's `suh` from one table, so they run
    once over all slots; each bank's GEMMs write only the rows of the slots
    routed to it, which is the contract of the Marlin-derived kernel (rows are
    addressed through the bank's block-sorted routing). A bank no slot routes
    to gets no blocks and reads none of its weights.
    """
    ops = _ops()
    C = ops._C
    tokens, hidden = x.shape
    if tokens == 0:
        return out
    top_k = topk_ids.shape[1]
    slots = tokens * top_k
    inter = suh2.shape[1]
    ids = topk_ids.to(torch.int32).contiguous()
    block = ops.moe_block_size(tokens, top_k, num_experts)
    if (
        len(banks) == 2
        and ids.numel() <= ALIGN_MAX_SLOTS
        and envs.VLLM_EXL3_FUSED_ALIGN
    ):
        routings = list(
            align_two_banks(
                ids, block, num_experts, banks[0].expert_map, banks[1].expert_map
            )
        )  # fmt: skip
    else:
        routings = [
            moe_align_block_size(
                ids, block, num_experts, bank.expert_map, ignore_invalid_experts=True
            )
            for bank in banks
        ]
    f16 = dict(dtype=torch.float16, device=x.device)
    xh = torch.empty((2 * slots, hidden), **f16)
    C.moe_had_in(x.contiguous(), suh13, ids, xh)
    gu = torch.empty((slots, 2 * inter), **f16)

    def cb(bank):
        return codebook if bank.codebook is None else bank.codebook

    def gemm1(bank, routing, scratch):
        C.moe_gemm(xh, bank["w13"], gu, bank["svh13"], *routing, block, inter,
                   cb(bank), scratch=scratch)  # fmt: skip

    _run_banks(banks, routings, gemm1)
    act = torch.empty((slots, inter), **f16)
    xd = torch.empty((slots, inter), **f16)
    C.moe_glu_had_in(gu, suh2, ids, act, xd, swiglu_limit)
    yd = xh[:slots]  # the gate slab is dead after the first GEMMs

    def gemm2(bank, routing, scratch):
        C.moe_gemm(xd, bank["w2"], yd, bank["svh2"], *routing, block, 0, cb(bank),
                   scratch=scratch)  # fmt: skip

    _run_banks(banks, routings, gemm2)
    C.moe_combine(
        yd, topk_weights.to(torch.float32).contiguous(), ids, num_experts, out
    )
    return out


def exl3_expert_codebook(prefix: str, quant_cfg: dict[str, Any]) -> str:
    """The codebook of the routed experts at `prefix`: the decoder's from
    `codebook`, the DSpark drafter's (layers from num_hidden_layers on) MCG
    unless the config says otherwise."""
    match = _EXPERTS_RE.search(prefix)
    num_layers = get_current_vllm_config().model_config.hf_text_config.num_hidden_layers
    if match is not None and int(match.group(1)) >= num_layers:
        return quant_cfg.get("mtp_codebook", "mcg")
    return quant_cfg.get("codebook", "mul1")
