# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 quantization methods on NVIDIA GPUs before SM100.

`DeepseekV4FP8Config` asks this module, on CUDA only, for the methods of
the MXFP8 linear layers and of the MXFP4 routed experts:

- On A100 (SM80) and H100 (SM90, except at TP1) the MXFP8 linear layers run
  as BF16 GEMMs on weights dequantized once at load, and decode steps of a few
  rows on an FP8 GEMV kernel that reads a packed copy of the FP8 weights.
- On A100 and H100 the Marlin MXFP4 experts pad the per-rank intermediate
  size to a multiple of 64 instead of 128, and leave their top-k reduction to
  the next mHC boundary. vLLM picks the experts' backend: Marlin on A100,
  Humming on H100 unless `--moe-backend marlin` is given.

Every other GPU gets the stock methods.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.expert_banks import (
    BankLayout,
    ExpertBank,
    ExpertBanks,
    HostStaging,
    empty_pinned,
    expert_map_of,
    host_bank_from_cpu,
    plan_host_experts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
    fused_marlin_moe,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        ExpertTokensMetadata,
    )
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

logger = init_logger(__name__)


def mxfp8_linear_as_bf16() -> bool:
    """Whether the MXFP8 linear layers run as BF16 GEMMs: on A100 (SM80) and
    H100 (SM90), whose MXFP8 kernels (Marlin, Humming) are slower than cuBLAS
    on the weights dequantized once at load at decode sizes. SM80 always does
    (its attention reads the BF16 `wo_a` weight); SM90 only when no MXFP8
    linear backend is requested explicitly and not at TP1, where every rank
    holds whole dense layers and the BF16 copy and the GEMV's packed copy cost
    12.4 GiB per GPU for DeepSeek-V4.1-Flash, against about 1% of decode time."""
    if current_platform.is_device_capability(80):
        return True
    if not current_platform.is_device_capability(90):
        return False
    if get_tensor_model_parallel_world_size() == 1:
        return False
    kernel_config = get_current_vllm_config().kernel_config
    overrides = kernel_config.linear_backend_per_quant or {}
    return (overrides.get("mxfp8") or kernel_config.linear_backend) == "auto"


# Decode steps of at most this many rows run the MXFP8 linear layers on the
# FP8 GEMV kernel (``specialized_decode/ampere/gemv.py``), which reads the FP8
# weights, half the bytes of the BF16 copy. Larger steps and prefill keep
# cuBLAS on the BF16 copy. On H100 at TP8 a layer's dense GEMMs take 0.65x
# cuBLAS's time at 6 rows, 0.71x at 12 and 0.77x at 24, and about the same
# time at 48. The packed copy costs N x K bytes per layer (about 29 MB per
# decoder layer, 1.2 GB per GPU at TP8), taken from the KV cache.
GEMV_MAX_ROWS = 24


def pack_for_gemv(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The GEMV kernel's copy of an MXFP8 weight `[N, K]` with row-expanded
    UE8M0 scales `[N, K / 32]`, or None for a weight it cannot take: a
    shape that is not whole 32 x 32 blocks, scales that differ within a block's
    rows, or a scale above `2^7`."""
    from .specialized_decode.ampere.gemv import GROUP, MAX_SCALE_CODE, pack_weight

    n, k = weight.shape
    if weight.element_size() != 1 or n % GROUP or k % GROUP:
        return None
    codes = scales[:n, : k // GROUP].contiguous().view(torch.uint8)
    blocks = codes.view(n // GROUP, GROUP, k // GROUP)
    if not torch.equal(blocks, blocks[:, :1].expand_as(blocks)):
        return None
    if int(codes.max()) > MAX_SCALE_CODE:
        return None
    return pack_weight(weight, codes)


def unpack_gemv_weight(
    packed: torch.Tensor, factors: torch.Tensor, n: int, k: int
) -> torch.Tensor:
    """The BF16 weight `[N, K]` of a `pack_weight` copy: the inverse of its
    byte permutation, times each 32 x 32 block's `2^(s - 127)` (exact in
    BF16, as the load-time dequantization)."""
    from .specialized_decode.ampere.gemv import GROUP, TILE_ROWS

    out = torch.empty((n, k), dtype=torch.bfloat16, device=packed.device)
    # One pass: the inverse permutation and the FP8 -> BF16 conversion.
    out.view(n // TILE_ROWS, 2, 8, k // GROUP, 4, 4, 2).copy_(
        packed.view(torch.float8_e4m3fn)
        .view(n // TILE_ROWS, k // GROUP, 8, 4, 4, 2, 2)
        .permute(0, 6, 2, 1, 3, 4, 5)
    )
    # Each factor word holds the BF16 bits of 2^(s - 7) twice; 2^(s - 127) is
    # that times 2^-120.
    exp = ((factors & 0xFFFF) >> 7) - 120 - 127
    scale = torch.exp2(exp.to(torch.float32)).to(torch.bfloat16)
    scale = scale.repeat_interleave(GROUP, dim=0)  # [N, K / 32]
    out.view(n, k // GROUP, GROUP).mul_(scale.unsqueeze(-1))
    return out


@functools.cache
def bf16_mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """`ModelOptLinearMethod` with the MXFP8 weights dequantized to BF16 at
    load (the emulation kernel) instead of the platform's MXFP8 kernel, and
    decode steps of at most `GEMV_MAX_ROWS` rows on the FP8 GEMV kernel."""
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
    )

    import vllm.envs as envs
    from vllm.model_executor.utils import replace_parameter

    from .specialized_decode.ampere.gemv import mxfp8_gemv

    class DecodeGemvMxfp8LinearKernel(EmulationMxfp8LinearKernel):
        """BF16 cuBLAS on the weights dequantized at load, and the FP8 GEMV
        on a packed copy of the FP8 weights for small decode steps."""

        # The packed weights, their scale factors and their own ticket
        # counters (one per 16 rows; projections of one layer run on several
        # streams at once), or None when the GEMV cannot take the weight.
        gemv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        # [N, K] of a layer whose only weight copy is the GEMV's packed one,
        # dequantized per step for steps larger than the GEMV takes
        # (VLLM_DSV41_DENSE_FP8_RESIDENT); None otherwise.
        fp8_resident: tuple[int, int] | None = None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            weight, scales = layer.weight, layer.weight_scale
            assert isinstance(weight, torch.Tensor)
            assert isinstance(scales, torch.Tensor)
            packed = None
            if self.config.bmm_batch_size is None:
                packed = pack_for_gemv(weight.data, scales.data)
            if (
                packed is not None
                and envs.VLLM_DSV41_DENSE_FP8_RESIDENT
                and weight.element_size() == 1
            ):
                # The packed copy is a byte permutation of the FP8 weight, so it
                # is the only copy kept: a third of the FP8 + BF16 pair. The
                # batched wo_a (which the SM80 attention reads as BF16) is
                # never packed, so stays BF16. A weight reload cannot refill a
                # dropped weight.
                self.fp8_resident = tuple(weight.shape)
                # Write the packed bytes over the FP8 weight's own storage: a
                # freed weight leaves a hole in the allocator's segments that
                # the KV cache (allocated outside them) never gets back.
                w = weight.data
                if w.is_contiguous() and w.untyped_storage().nbytes() == w.numel():
                    w.view(torch.uint8).view(-1).copy_(packed[0].view(-1))
                    packed = (w.view(torch.uint8).view(packed[0].shape), packed[1])
                empty = torch.empty(0, dtype=weight.dtype, device=weight.device)
                replace_parameter(layer, "weight", empty)
                replace_parameter(layer, "weight_scale", empty.view(torch.uint8))
            else:
                super().process_weights_after_loading(layer)
            if self.gemv is not None:
                # A reload of the weights (reload_weights, a weight update in
                # RL) runs this again, and captured CUDA graphs read the first
                # packed copy by its address: write the new one into it. (A
                # reload in the kernel's own format copies only the layer's
                # parameters and leaves the packed copy as it was.)
                if packed is None:
                    raise RuntimeError(
                        "reloaded MXFP8 weights no longer fit the FP8 GEMV"
                    )
                self.gemv[0].copy_(packed[0])
                self.gemv[1].copy_(packed[1])
            elif packed is not None:
                blocks, factors = packed
                counters = torch.zeros(
                    blocks.shape[0], dtype=torch.int32, device=blocks.device
                )
                self.gemv = (blocks, factors, counters)

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (
                self.gemv is not None
                and bias is None
                and x.dim() == 2
                and 0 < x.shape[0] <= GEMV_MAX_ROWS
                and x.dtype == torch.bfloat16
                and x.stride(1) == 1
                and x.stride(0) % 8 == 0
                and x.data_ptr() % 16 == 0
            ):
                blocks, factors, counters = self.gemv
                return mxfp8_gemv(x, blocks, factors, counters=counters)
            if self.fp8_resident is not None:
                assert self.gemv is not None
                wb = unpack_gemv_weight(*self.gemv[:2], *self.fp8_resident)
                return torch.nn.functional.linear(x, wb.to(x.dtype), bias)
            return super().apply_weights(layer, x, bias)

    class BF16Mxfp8LinearMethod(ModelOptLinearMethod):
        """The MXFP8 linear layer as a BF16 GEMM on dequantized weights."""

        # As declared by `ModelOptLinearMethod`, which holds any selected
        # kernel; mypy would otherwise type it from the assignment below.
        kernel: Any

        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            logger.info_once(
                "DeepSeek-V4.1 MXFP8 linear layers: BF16 GEMMs on weights "
                "dequantized at load, FP8 GEMV up to %d rows, in place of %s",
                GEMV_MAX_ROWS,
                type(self.kernel).__name__,
            )
            self.kernel = DecodeGemvMxfp8LinearKernel(
                Mxfp8LinearLayerConfig(
                    weight_shape=self.fmt.kernel_weight_shape(layer),
                    bmm_batch_size=getattr(layer, "bmm_batch_size", None),
                )
            )

    return BF16Mxfp8LinearMethod


def mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """The method of the MXFP8 linear layers (`mxfp8_linear_as_bf16`)."""
    if mxfp8_linear_as_bf16():
        return bf16_mxfp8_linear_method_cls()
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

    return ModelOptLinearMethod


@functools.cache
def _identity_index(device: torch.device, length: int) -> torch.Tensor:
    """`arange(length)` as INT32 on `device`, one copy per process: a
    weight reload rebuilds the experts, and the captured CUDA graphs keep
    reading this address."""
    return torch.arange(length, dtype=torch.int32, device=device)


class DeferringMarlinExperts(MarlinExperts):
    """Marlin's experts that can leave the top-k reduction to the next mHC
    boundary's fused all-reduce (`AllReduceMHC.finalize`), as SM100's
    TRT-LLM-Gen experts do: when the layer's config defers a call, GEMM2
    writes its rows unweighted, one per route, and the boundary weights and
    sums them and adds the shared output inside the all-reduce. The rows are
    in route order, so the boundary's row index is the identity: one copy
    per device (`_identity_index`) serves every deferred call (Marlin's
    `post_gemm2_hook` path would build it with a kernel per call)."""

    route_index: torch.Tensor | None = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Take the deferred calls' row index, outside any CUDA graph."""
        super().process_weights_after_loading(layer)
        if self.moe_config.use_deferred_moe_finalize:
            max_num_tokens = self.moe_config.defer_moe_finalize_max_num_tokens
            assert max_num_tokens > 0 and self.w1_scale is not None
            self.route_index = _identity_index(
                self.w1_scale.device, max_num_tokens * self.moe_config.experts_per_token
            )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> UnfinalizedMoEOutput | None:
        # The layer routes the output by the same answer, so a call it defers
        # must defer.
        if not self.moe_config.should_defer_moe_finalize(hidden_states.shape[0]):
            super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
            return None
        if (
            self.post_gemm2_hook is not None
            or self._lora_context is not None
            or apply_router_weight_on_input
            or expert_map is not None
        ):
            raise NotImplementedError(
                "A deferred Marlin call takes no post-GEMM2 hook, LoRA, router "
                "weights on the input or expert map."
            )
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.route_index is not None
        num_routes = topk_ids.numel()
        if self.expert_banks is not None:
            rows = self.apply_banks(
                hidden_states,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                workspace13,
                workspace2,
                apply_router_weight_on_input=False,
                mul_topk_weights_in_gemm2=False,
            )
            return UnfinalizedMoEOutput(
                gemm2_permuted=rows.view(num_routes, -1),
                expert_weights=topk_weights,
                expanded_idx_to_permuted_idx=self.route_index[:num_routes].view_as(
                    topk_ids
                ),
                route_major=True,
            )
        routes: list[torch.Tensor] = []
        # As MarlinExperts.apply, but GEMM2 leaves its rows unweighted and
        # moe_sum keeps them.
        fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            quant_type_id=self.quant_type_id,
            global_num_experts=global_num_experts,
            activation=activation,
            activation_func=self.activation,
            activation_config=self.activation_config,
            moe_sum=lambda rows, *_: routes.append(rows),
            output=output,
            # Swapped as in MarlinExperts.apply (see workspace_shapes).
            intermediate_cache13=workspace2,
            intermediate_cache2=workspace13,
            mul_topk_weights_in_gemm2=False,
        )
        return UnfinalizedMoEOutput(
            gemm2_permuted=routes[0].view(num_routes, -1),
            expert_weights=topk_weights,
            expanded_idx_to_permuted_idx=self.route_index[:num_routes].view_as(
                topk_ids
            ),
            route_major=True,
        )


# The routed experts' parameters `Mxfp4MoEMethod.create_weights` registers
# (without expert bias), in `prepare_moe_mxfp4_layer_for_marlin`'s order.
_EXPERT_PARAMS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


class MarlinMxfp4MoEMethod(Mxfp4MoEMethod):
    """The MXFP4 routed experts on SM80 and SM90: with the Marlin backend, the
    per-rank intermediate size is padded to a multiple of 64 instead of 128.

    Marlin's MXFP4 path rounds the intermediate size up to 128, but Marlin
    needs only 64, its smallest N tile of GEMM1 and K tile of GEMM2 (as
    `marlin_moe_padded_intermediate` states). At TP8 the 2304-wide experts
    leave 288 columns per rank: 384 with 128, so a quarter of every expert's
    bytes are zeros, and 320 with 64. The padded weights are zero, so the
    products are unchanged; only FP32 summation orders change (GEMM2's K
    split, and how the GEMMs split their work across SMs).

    The backend is vLLM's choice: Marlin on SM80; on SM90, Humming with block
    FP8 activations unless `--moe-backend marlin` is given.

    With `moe_expert_offload_gb`, a Marlin layer keeps the routed experts
    `plan_host_experts` picks in pinned host memory as a second bank
    (expert_banks.py). The placement is decided before the weights load:
    the layer's parameters hold only its GPU experts and the loader writes the
    host experts straight into host memory, so the full set of experts is never
    in GPU memory at once (DeepSeek-V4.1-Flash has 67 GiB of experts per GPU at
    TP4)."""

    # Host experts are repacked for Marlin on the GPU this many bytes of
    # checkpoint weights at a time.
    _HOST_REPACK_CHUNK_BYTES = 256 << 20

    def __init__(self, moe: FusedMoEConfig, activation_key: QuantKey | None = None):
        super().__init__(moe, activation_key=activation_key)
        if (
            current_platform.is_device_capability(90)
            or current_platform.is_device_capability(80)
        ) and self.experts_cls is MarlinExperts:
            # SM90 fuses the TP all-reduce into the mHC boundaries and SM80
            # reduces at them with its own kernel; both can take the top-k
            # reduction too.
            self.experts_cls = DeferringMarlinExperts

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        """The stock sizes, except the Marlin intermediate size (class
        docstring)."""
        hidden_size, rounded = super().maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
        )
        if self.mxfp4_backend == Mxfp4MoeBackend.MARLIN:
            rounded = round_up(intermediate_size_per_partition, 64)
        return hidden_size, rounded

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        layout = self._plan_expert_banks(
            layer, num_experts, hidden_size, intermediate_size_per_partition
        )
        if layout is None:
            return super().create_weights(
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **extra_weight_attrs,
            )
        device = torch.get_default_device()
        # Declare the full-size parameters without memory, then give each a
        # GPU tensor of the GPU experts and a host tensor of the host experts.
        with torch.device("meta"):
            super().create_weights(
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **extra_weight_attrs,
            )
        staging = HostStaging()
        # Padding columns (the intermediate size rounded up for Marlin) are
        # never written by the loader and must read as zero.
        padded = (
            intermediate_size_per_partition != self.moe.intermediate_size_per_partition
        )
        host_device = "meta" if device.type == "meta" else "cpu"
        for name in _EXPERT_PARAMS:
            meta = getattr(layer, name)
            assert meta.shape[0] == num_experts
            gpu = torch.nn.Parameter(
                torch.zeros(
                    (layout.num_gpu, *meta.shape[1:]), dtype=meta.dtype, device=device
                ),
                requires_grad=False,
            )
            # Checkpoint layout, read once by the Marlin repack: plain pages,
            # touched only by the loader.
            host = torch.empty(
                (layout.num_host, *meta.shape[1:]), dtype=meta.dtype, device=host_device
            )
            if padded and host_device == "cpu":
                host.zero_()
            # The loader attributes (weight_loader, quant_method, ...).
            gpu.__dict__.update(meta.__dict__)
            # The host tensor itself goes to a parameter object the loader
            # can be called with; only `staging` refers to its memory.
            gpu.weight_loader = _bank_weight_loader(
                meta.weight_loader, meta.__dict__, staging, name, layout
            )
            layer.register_parameter(name, gpu)
            staging.tensors[name] = host
        self._bank_layout = layout
        self._bank_host_params = staging
        # Read now: the vLLM config context is not guaranteed after loading.
        self._bank_stage_tokens = (
            get_current_vllm_config().offload_config.uva.moe_expert_stage_tokens
        )

    def _plan_expert_banks(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
    ) -> BankLayout | None:
        if self.mxfp4_backend != Mxfp4MoeBackend.MARLIN or self.moe.has_bias:
            return None
        from vllm.model_executor.models.utils import extract_layer_index

        # Bytes per expert in the checkpoint's and Marlin's layouts alike:
        # 4-bit weights, one E8M0 scale per 32.
        n13 = self.moe.w13_num_shards * intermediate_size_per_partition
        expert_bytes = (
            n13 * hidden_size // 2
            + n13 * hidden_size // 32
            + hidden_size * intermediate_size_per_partition // 2
            + hidden_size * intermediate_size_per_partition // 32
        )
        layer_index = extract_layer_index(layer.layer_name)
        host_experts = plan_host_experts(layer_index, num_experts, expert_bytes)
        if not host_experts:
            return None
        if self.moe.moe_parallel_config.use_ep or num_experts != self.moe.num_experts:
            raise ValueError(
                "moe_expert_offload_gb does not support expert parallelism or "
                "redundant experts."
            )
        return BankLayout(host_experts, num_experts)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layout: BankLayout | None = getattr(self, "_bank_layout", None)
        if layout is None:
            return super().process_weights_after_loading(layer)
        # The kernel and captured CUDA graphs keep reading the first banks.
        self._bank_host_params.check_loading()
        # The layer's parameters are the GPU bank: convert them as the whole
        # layer would be, against its expert count.
        self.num_experts = layout.num_gpu
        try:
            super().process_weights_after_loading(layer)
        finally:
            self.num_experts = layout.num_experts
        device = layer.w13_weight.device
        host = self._repack_host_experts(layer, device)
        # Free the checkpoint-layout copy now, layer by layer: replace_parameter
        # keeps the loaders (and so anything they reach) for reloads.
        self._bank_host_params.release()
        gpu_ids = torch.tensor(layout.gpu_experts, dtype=torch.long, device=device)
        gpu = ExpertBank(
            {
                "w13": layer.w13_weight,
                "w2": layer.w2_weight,
                "w13_scale": layer.w13_weight_scale,
                "w2_scale": layer.w2_weight_scale,
            },
            expert_map_of(gpu_ids, layout.num_experts),
        )
        banks = ExpertBanks(
            gpu,
            host_bank_from_cpu(host, layout.host_experts, layout.num_experts, device),
            self._bank_stage_tokens,
        )
        experts = self.moe_kernel.fused_experts
        assert isinstance(experts, MarlinExperts)
        experts.set_expert_banks(banks)
        layer.expert_banks = banks

    def _repack_host_experts(
        self, layer: torch.nn.Module, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Marlin's layout of the host experts, in exact-size pinned memory,
        repacked on `device` a chunk of experts at a time."""
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
            prepare_moe_mxfp4_layer_for_marlin,
        )

        raw = self._bank_host_params.tensors
        names = _EXPERT_PARAMS
        bank_names = ("w13", "w2", "w13_scale", "w2_scale")
        num_host = raw["w13_weight"].shape[0]
        expert_bytes = sum(raw[n][0].numel() * raw[n].element_size() for n in names)
        step = max(1, self._HOST_REPACK_CHUNK_BYTES // expert_bytes)
        out: dict[str, torch.Tensor] = {}
        for start in range(0, num_host, step):
            chunk = [raw[n].data[start : start + step].to(device) for n in names]
            w13, w2, w13_scale, w2_scale, _, _ = prepare_moe_mxfp4_layer_for_marlin(
                layer, chunk[0], chunk[1], chunk[2], chunk[3], None, None
            )
            for name, t in zip(bank_names, (w13, w2, w13_scale, w2_scale)):
                if name not in out:
                    out[name] = empty_pinned((num_host, *t.shape[1:]), t.dtype)
                out[name][start : start + t.shape[0]].copy_(t)
        return out


def _bank_weight_loader(
    loader: Callable[..., Any],
    attrs: dict[str, Any],
    staging: HostStaging,
    name: str,
    layout: BankLayout,
) -> Callable[..., Any]:
    """`loader` with each expert redirected to its bank: the GPU parameter it
    is called with, or the host tensor `staging` holds under `name` (wrapped
    in a parameter carrying the loader attributes `attrs`), at the expert's
    index there."""

    def bank_loader(
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ):
        if expert_id is None or not 0 <= expert_id < layout.num_experts:
            raise ValueError(
                f"{weight_name}: expert banks load one expert at a time, got "
                f"expert {expert_id} of a tensor of shape {tuple(loaded_weight.shape)}"
            )
        index = layout.gpu_index[expert_id]
        if index < 0:
            host = torch.nn.Parameter(staging.get(name), requires_grad=False)
            host.__dict__.update(attrs)
            param, index = host, layout.host_index[expert_id]
        return loader(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            index,
            return_success=return_success,
        )

    return bank_loader


def mxfp4_moe_method(moe: FusedMoEConfig) -> Mxfp4MoEMethod:
    """The method of the MXFP4 routed experts: `MarlinMxfp4MoEMethod`
    on A100 (SM80) and H100 (SM90), the stock method elsewhere, with the
    checkpoint's MXFP8 activation."""
    method_cls = (
        MarlinMxfp4MoEMethod
        if current_platform.is_device_capability(80)
        or current_platform.is_device_capability(90)
        else Mxfp4MoEMethod
    )
    return method_cls(moe, activation_key=kMxfp8Dynamic)
