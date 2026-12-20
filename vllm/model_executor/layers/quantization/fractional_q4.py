# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Meta's ``fractional_q4`` checkpoints (Muse Glimmer 1.5 INT4) as trained:
INT4 weights with an FP16 scale and FP16 fractional zero point per group of
256 (``w = (q + offset) * scale``) and dynamic per-token symmetric INT8
activations, on INT8 tensor cores (sm80+).

The packed codes, scales and offsets load as stored; each linear's codes are
reordered once into the kernel layout (``pack_q4_zpf16_linear``). The
embedding table is gathered and dequantized per token with Meta's formula.
Kernels: ``utils/q4_zpf16_a8`` (ported from ExecuTorch).

Row-parallel layers (o_proj, down_proj) hold a K shard under tensor
parallelism, but training quantized each token over its full row; by default
the row amax is all-gathered across ranks so the INT8 scale is the trained
one (``VLLM_FRACTIONAL_Q4_TP_AMAX=local`` uses the shard's own amax instead).

The loader/linear-method layout follows the community ``glimmer_q4`` plugin
(github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090, Apache-2.0).
"""

import os
from typing import Any

import torch
from torch.nn import Parameter

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    RowParallelLinear,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

GROUP_SIZE = 256
# Meta's eager BF16 reference math instead of the integer kernels, for
# end-to-end accuracy comparisons.
# 1: BF16 weight and activation as in torchao_8da4w_reference.py; 2: FP32.
_REFERENCE = int(os.environ.get("VLLM_FRACTIONAL_Q4_REFERENCE", "0"))
# BF16 activations (no INT8 quantization), for measuring what the trained
# INT8 activation recipe costs or gains.
_A16 = os.environ.get("VLLM_FRACTIONAL_Q4_A16", "0") == "1"


def _fractional_q4_quant(
    x: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float,
    gate: torch.Tensor | None,
    amax: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8 import (
        dispatch,
        fused_quant,
    )

    if x.shape[1] > fused_quant.MAX_ROW:
        assert norm_weight is None and gate is None
        return dispatch.act_quant(x, GROUP_SIZE, amax)
    return fused_quant.quantize_rows(x, GROUP_SIZE, norm_weight, eps, gate, amax)


def _fractional_q4_quant_fake(
    x: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float,
    gate: torch.Tensor | None,
    amax: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    return (
        x.new_empty((m, k), dtype=torch.int8),
        x.new_empty((m,), dtype=torch.float16),
        x.new_empty((m, k // GROUP_SIZE), dtype=torch.int32),
    )


def _fractional_q4_amax(x: torch.Tensor, gate: torch.Tensor | None) -> torch.Tensor:
    from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8 import fused_quant

    return fused_quant.rows_amax(x, gate)


def _fractional_q4_amax_fake(
    x: torch.Tensor, gate: torch.Tensor | None
) -> torch.Tensor:
    return x.new_empty((x.shape[0],), dtype=torch.float32)


def _fractional_q4_gemm(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    gated: bool,
) -> torch.Tensor:
    from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8 import dispatch

    if _REFERENCE:
        return dispatch.reference_gemm(
            codes, a_scale, qdata, scale, offset, gated, fp32=_REFERENCE == 2
        )
    return dispatch.run_quantized(
        gated, codes, a_scale, group_sum, qdata, scale, offset
    )


def _fractional_q4_gemm_fake(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    group_sum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    gated: bool,
) -> torch.Tensor:
    n = qdata.shape[0] // 2 if gated else qdata.shape[0]
    return codes.new_empty((codes.shape[0], n), dtype=torch.bfloat16)


for _name, _func, _fake in (
    ("fractional_q4_quant", _fractional_q4_quant, _fractional_q4_quant_fake),
    ("fractional_q4_amax", _fractional_q4_amax, _fractional_q4_amax_fake),
    ("fractional_q4_gemm", _fractional_q4_gemm, _fractional_q4_gemm_fake),
):
    direct_register_custom_op(
        op_name=_name, op_func=_func, mutates_args=[], fake_impl=_fake
    )


class FractionalQ4Config(QuantizationConfig):
    def __init__(self, group_size: int = GROUP_SIZE) -> None:
        super().__init__()
        if group_size != GROUP_SIZE:
            raise ValueError(
                f"fractional_q4 supports group_size {GROUP_SIZE}, got {group_size}"
            )
        self.group_size = group_size
        mode = os.environ.get("VLLM_FRACTIONAL_Q4_TP_AMAX", "global")
        if mode not in ("global", "local"):
            raise ValueError(f"VLLM_FRACTIONAL_Q4_TP_AMAX={mode!r}: global or local")
        self.global_amax = mode == "global"

    def __repr__(self) -> str:
        return (
            f"FractionalQ4Config(group_size={self.group_size}, "
            f"global_amax={self.global_amax})"
        )

    def get_name(self) -> QuantizationMethods:
        return "fractional_q4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        # INT8 mma and dp4a.
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FractionalQ4Config":
        return cls(group_size=int(config.get("group_size", GROUP_SIZE)))

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if "vision" in prefix:
            # The vision tower uses other formats (int4 affine gs32 and int8
            # gs32), which this method does not load.
            if isinstance(layer, LinearBase):
                return FractionalQ4UnsupportedMethod(prefix)
            return None
        if isinstance(layer, ParallelLMHead):
            return FractionalQ4LinearMethod(self, vocab=True)
        if isinstance(layer, VocabParallelEmbedding):
            return FractionalQ4EmbeddingMethod()
        if isinstance(layer, LinearBase):
            return FractionalQ4LinearMethod(self)
        return None


_WARMED: set[tuple[int, int, bool]] = set()


def _warmup_once(layer, qdata, scale, offset) -> None:
    """Compile each weight shape's kernel variants at load time, not on a
    request."""
    from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8 import dispatch

    if _REFERENCE or _A16 or not qdata.is_cuda:
        return
    # The gate/up projection runs with the fused SwiGLU epilogue.
    gated = getattr(layer, "prefix", "").endswith("gate_up_proj")
    # lm_head sees one row per sequence, a prefill chunk only for prompt logprobs.
    max_m = 512 if qdata.shape[0] > 65536 else 8192
    key = (qdata.shape[0], qdata.shape[1], gated)
    if key not in _WARMED:
        _WARMED.add(key)
        dispatch.warmup(qdata, scale, offset, gated, max_m)


def _plain_params(layer, rows, cols, extra):
    """Packed codes, scale and offset for the vocab-parallel layers, which
    shard by row with their own weight loader."""
    for name, shape, dtype in (
        ("weight_packed", (rows, cols // 2), torch.uint8),
        ("weight_scale", (rows, cols // GROUP_SIZE), torch.float16),
        ("weight_offset", (rows, cols // GROUP_SIZE), torch.float16),
    ):
        p = Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        set_weight_attrs(p, {"output_dim": 0, "input_dim": 1, **extra})
        layer.register_parameter(name, p)


@register_weight_loader_v2_supported_method
class FractionalQ4LinearMethod(LinearMethodBase):
    def __init__(self, quant_config: FractionalQ4Config, vocab: bool = False) -> None:
        self.quant_config = quant_config
        self.vocab = vocab

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        k = input_size_per_partition
        n = sum(output_partition_sizes)
        if k % GROUP_SIZE:
            raise ValueError(
                f"fractional_q4: input size per partition {k} is not a multiple "
                f"of {GROUP_SIZE}"
            )
        if self.vocab:
            _plain_params(layer, n, k, extra_weight_attrs)
            return
        weight_loader = extra_weight_attrs["weight_loader"]
        layer.register_parameter(
            "weight_packed",
            PackedvLLMParameter(
                data=torch.empty(n, k // 2, dtype=torch.uint8),
                input_dim=1,
                output_dim=0,
                packed_dim=1,
                packed_factor=2,
                weight_loader=weight_loader,
            ),
        )
        for name in ("weight_scale", "weight_offset"):
            layer.register_parameter(
                name,
                GroupQuantScaleParameter(
                    data=torch.empty(n, k // GROUP_SIZE, dtype=torch.float16),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=weight_loader,
                ),
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8.q4_zpf16_a8_quantized_gemm import (  # noqa: E501
            pack_q4_zpf16_linear,
        )

        qdata = pack_q4_zpf16_linear(layer.weight_packed.data).contiguous()
        scale = layer.weight_scale.data.contiguous()
        offset = layer.weight_offset.data.contiguous()
        for name in ("weight_packed", "weight_scale", "weight_offset"):
            delattr(layer, name)
        layer.register_parameter("q4_qdata", Parameter(qdata, requires_grad=False))
        layer.register_parameter("q4_scale", Parameter(scale, requires_grad=False))
        layer.register_parameter("q4_offset", Parameter(offset, requires_grad=False))
        _warmup_once(layer, qdata, scale, offset)
        layer.q4_row_parallel = (
            isinstance(layer, RowParallelLinear)
            and getattr(layer, "tp_size", 1) > 1
            and self.quant_config.global_amax
        )

    def quantize(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        norm_weight: torch.Tensor | None = None,
        eps: float = 0.0,
        gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-token INT8 activation of ``layer``'s input [T, K], optionally
        produced in the same kernel: Gemma RMSNorm of ``x`` with
        ``norm_weight``, or ``sigmoid(gate) * x``."""
        if _A16:
            if norm_weight is not None:
                xf = x.float()
                xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
                x = (xf * (norm_weight.float() + 1.0)).to(x.dtype)
            if gate is not None:
                x = torch.sigmoid(gate) * x
            return (x,)
        amax = None
        if getattr(layer, "q4_row_parallel", False):
            from vllm.distributed import tensor_model_parallel_all_gather

            local = torch.ops.vllm.fractional_q4_amax(x, gate).unsqueeze(0)
            amax = tensor_model_parallel_all_gather(local, dim=0).amax(dim=0)
        return torch.ops.vllm.fractional_q4_quant(x, norm_weight, eps, gate, amax)

    def apply_quantized(
        self,
        layer: torch.nn.Module,
        qx: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        gated: bool = False,
    ) -> torch.Tensor:
        if len(qx) == 1:
            from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8 import (
                dispatch,
            )

            return dispatch.dequant_linear_a16(
                qx[0], layer.q4_qdata, layer.q4_scale, layer.q4_offset, gated
            )
        return torch.ops.vllm.fractional_q4_gemm(
            *qx, layer.q4_qdata, layer.q4_scale, layer.q4_offset, gated
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        out = self.apply_quantized(layer, self.quantize(layer, x2))
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])

    def apply_gated(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        """silu(gate) * up of a merged [gate; up] projection, fused into the
        GEMM epilogue."""
        x2 = x.reshape(-1, x.shape[-1])
        out = self.apply_quantized(layer, self.quantize(layer, x2), gated=True)
        return out.reshape(*x.shape[:-1], out.shape[-1])


class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """Gathers the selected rows and dequantizes them with Meta's formula,
    ``bf16((q + offset) * scale)`` in FP32."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        h = input_size_per_partition
        if h % GROUP_SIZE:
            raise ValueError(f"fractional_q4: hidden size {h} is not a multiple of 256")
        _plain_params(layer, sum(output_partition_sizes), h, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        raise RuntimeError("fractional_q4: the embedding table is not a linear")

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        p = layer.weight_packed[input_]
        s = layer.weight_scale[input_].float()
        o = layer.weight_offset[input_].float()
        lead = input_.shape
        h = p.shape[-1] * 2
        q = torch.stack([p & 0x0F, p >> 4], dim=-1).reshape(
            *lead, h // GROUP_SIZE, GROUP_SIZE
        )
        w = (q.float() + o[..., None]) * s[..., None]
        return w.reshape(*lead, h).to(torch.bfloat16)


class FractionalQ4UnsupportedMethod(UnquantizedLinearMethod):
    """Placeholder for vision linears: constructing them is fine (the tower is
    skipped when image and video inputs are disabled), running them is not."""

    def __init__(self, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix

    def apply(self, layer, x, bias=None):
        raise NotImplementedError(
            f"fractional_q4: {self.prefix} uses the vision encoder's int4/int8 "
            "gs32 formats, which are not loaded; serve with "
            '--limit-mm-per-prompt \'{"image":0,"video":0}\''
        )
