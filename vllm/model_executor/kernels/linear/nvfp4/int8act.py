# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 weights with per-token INT8 activations on INT8 tensor cores (sm80+).

Selected by VLLM_NVFP4_A8: ``all`` routes every NVFP4 linear here, ``mlp``
only the MLP projections (whose activations Meta's NVFP4 checkpoint was
trained to quantize); the rest keep Marlin W4A16. Weights and block scales
stay as loaded; each output row gets its partition's global scale, so merged
projections keep per-partition scales exactly.
"""

import os

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.utils.torch_utils import direct_register_custom_op

from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig
from .marlin import MarlinNvFp4LinearKernel

MODE = os.environ.get("VLLM_NVFP4_A8", "")
GROUP = 256


def _gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    weight: torch.Tensor,
    block_scale: torch.Tensor,
    row_scale: torch.Tensor,
    gated: bool,
) -> torch.Tensor:
    from vllm.model_executor.layers.quantization.utils import nvfp4_a8

    return nvfp4_a8.nvfp4_a8_gemm(
        a, a_scale, weight, block_scale, row_scale, gated, nvfp4_a8.lookup(
            "gate_up" if gated else "linear", a.shape[0], weight.shape[0],
            a.shape[1], a.device)
    )  # fmt: skip


def _gemm_fake(a, a_scale, weight, block_scale, row_scale, gated):
    n = weight.shape[0] // 2 if gated else weight.shape[0]
    return a.new_empty((a.shape[0], n), dtype=torch.bfloat16)


direct_register_custom_op(
    op_name="nvfp4_a8_gemm", op_func=_gemm, mutates_args=[], fake_impl=_gemm_fake
)


def uses_int8(layer: torch.nn.Module) -> bool:
    return getattr(layer, "nvfp4_a8", False)


def quantize(x: torch.Tensor, norm_weight=None, eps: float = 0.0):
    """Per-token INT8 (codes, scale) of BF16 [T, K], optionally of its Gemma
    RMSNorm with ``norm_weight``."""
    # Registers the fused quantizer op.
    import vllm.model_executor.layers.quantization.fractional_q4  # noqa: F401

    codes, scale, _ = torch.ops.vllm.fractional_q4_quant(
        x, norm_weight, eps, None, None
    )
    return codes, scale


def apply_quantized(layer: torch.nn.Module, qx, gated: bool = False) -> torch.Tensor:
    return torch.ops.vllm.nvfp4_a8_gemm(
        qx[0], qx[1], layer.weight, layer.nvfp4_a8_block_scale,
        layer.nvfp4_a8_row_scale, gated)  # fmt: skip


class Int8ActNvFp4LinearKernel(NvFp4LinearKernel):
    """INT8-activation NVFP4 GEMM for the layers VLLM_NVFP4_A8 selects,
    Marlin W4A16 for the others."""

    def __init__(self, config: NvFp4LinearLayerConfig) -> None:
        super().__init__(config)
        self.marlin = MarlinNvFp4LinearKernel(config)

    @classmethod
    def is_supported(cls, compute_capability=None):
        return True, None

    @classmethod
    def can_implement(cls, config):
        return True, None

    @classmethod
    def executed_activation_key(cls, activation_quant_key) -> QuantKey | None:
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        prefix = getattr(layer, "prefix", "")
        selected = MODE == "all" or (MODE == "mlp" and ".mlp." in prefix)
        k = layer.input_size_per_partition
        if not selected or k % GROUP or "vision" in prefix:
            layer.nvfp4_a8 = False
            self.marlin.process_weights_after_loading(layer)
            return
        widths = getattr(layer, "logical_widths", None) or [
            layer.output_size_per_partition
        ]
        per_part = layer.weight_scale_2.detach().float().reshape(-1)
        if per_part.numel() == 1:
            per_part = per_part.expand(len(widths))
        row_scale = torch.repeat_interleave(
            per_part.to(layer.weight.device),
            torch.tensor(widths, device=layer.weight.device),
        ).contiguous()
        layer.nvfp4_a8_row_scale = row_scale
        layer.nvfp4_a8_block_scale = (
            layer.weight_scale.data.view(torch.uint8).contiguous()
        )
        layer.nvfp4_a8 = True

    def apply_weights(self, layer, x, bias=None):
        if not layer.nvfp4_a8:
            return self.marlin.apply_weights(layer, x, bias)
        x2 = x.reshape(-1, x.shape[-1])
        out = apply_quantized(layer, quantize(x2))
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])
