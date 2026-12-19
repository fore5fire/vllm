# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native sequential MTP drafter (`MistralLarge5MTP`) for Mistral Large 5."""

import copy
import os
from collections.abc import Iterable
from typing import ClassVar

import regex as re
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.models.mistral.mistral_large5.nvidia.fp8_scales import (
    exclude_ml5_draft_latent_projections_without_fp8_scales,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.model import (
    _map_ml5_layer_subname,
    prepare_ml5_weights,
)
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
)
from vllm.platforms import current_platform

_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")

# Supported VLLM_MTP_DRAFT_HEAD modes (beyond default/bf16 and mxfp8):
#   - int4 / int4_g32 / int4_g64 / int4_g128: symmetric uint4b8 Marlin (no zp)
#     with per-group 6-point MSE scale search (~453/428/415 MB for 262K vocab).
#   - int4_asym / int4_asym_g32 / int4_asym_g64: asymmetric uint4 Marlin with
#     group zero-points (~478/440 MB for 262K vocab).
_INT4_MODES: dict[str, tuple[int, bool]] = {
    "int4": (32, False),
    "int4_g32": (32, False),
    "int4_g64": (64, False),
    "int4_g128": (128, False),
    "int4_asym": (32, True),
    "int4_asym_g32": (32, True),
    "int4_asym_g64": (64, True),
}
_INT4_MSE_ALPHAS: tuple[float, ...] = (1.0, 0.92, 0.85, 0.78, 0.72, 0.66)
# Minimum prefix shortlist covering Tekken v15's 1,000 control tokens + raw bytes.
_MIN_DRAFT_SHORTLIST = 1024

logger = init_logger(__name__)


def _quantize_chunk_uint4b8(
    w_chunk: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[rows, k]` BF16 weights to GPTQ-packed `int32` `[rows, k//8]`
    (`uint4b8`, codes 0..15 representing -8..+7) and BF16 scales `[rows, k//g]`.

    Uses a 6-point per-group MSE scale search (`_INT4_MSE_ALPHAS`) so outlier
    elements do not inflate the group scale. Bit-identical packing to
    `quant_utils.pack_rows` after `.T.contiguous()`.
    """
    rows, k = w_chunk.shape
    num_groups = k // group_size
    wg = w_chunk.float().view(rows, num_groups, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    nonzero = amax > 0.0
    safe_amax = torch.where(nonzero, amax, torch.ones_like(amax))

    best_err = torch.full((rows, num_groups, 1), float("inf"), device=w_chunk.device)
    best_q = torch.zeros_like(wg)
    best_sc = torch.ones((rows, num_groups, 1), dtype=torch.bfloat16, device=w_chunk.device)
    for alpha in _INT4_MSE_ALPHAS:
        sc_bf16 = (safe_amax * (alpha / 7.5)).to(torch.bfloat16)
        sc_f = sc_bf16.float().clamp(min=1e-30)
        q = torch.clamp(torch.round(wg / sc_f), -8.0, 7.0)
        err = (wg - q * sc_f).pow(2).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better, q, best_q)
        best_sc = torch.where(better, sc_bf16, best_sc)

    best_q = torch.where(nonzero, best_q, torch.zeros_like(best_q))
    best_sc = torch.where(nonzero, best_sc, torch.ones_like(best_sc))
    q_u8 = (best_q.to(torch.int32) + 8).to(torch.uint8).view(rows, k)
    q_pairs = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 4)).contiguous()
    return q_pairs.view(torch.int32), best_sc.squeeze(-1)


def _quantize_chunk_uint4_asym(
    w_chunk: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[rows, k]` BF16 weights to asymmetric `uint4` (codes 0..15)
    for Marlin AWQ-style `scalar_types.uint4` with per-group zero points."""
    rows, k = w_chunk.shape
    num_groups = k // group_size
    wg = w_chunk.float().view(rows, num_groups, group_size)
    wmin = torch.minimum(wg.amin(dim=-1, keepdim=True), torch.zeros(1, device=w_chunk.device))
    wmax = torch.maximum(wg.amax(dim=-1, keepdim=True), torch.zeros(1, device=w_chunk.device))
    span = (wmax - wmin).clamp(min=1e-5)
    sc_bf16 = (span / 15.0).to(torch.bfloat16)
    sc_f = sc_bf16.float().clamp(min=1e-30)
    zp = torch.round(-wmin / sc_f).clamp(0.0, 15.0).to(torch.int32)
    q_u8 = (torch.round(wg / sc_f).to(torch.int32) + zp).clamp(0, 15).to(torch.uint8).view(rows, k)
    q_pairs = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 4)).contiguous()
    return q_pairs.view(torch.int32), sc_bf16.squeeze(-1), zp.squeeze(-1)


def map_ml5_mtp_weight_name(
    raw_name: str,
    layer_offset: int,
    *,
    latent_moe_shortcut: bool,
) -> str | None:
    """Map a consolidated `mtp_*` checkpoint weight to `MistralLarge5MTP`."""
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not latent_moe_shortcut:
        raise ValueError(
            f"The MTP head has {raw_name}: it was trained with shortcut MoE, "
            "but params.json does not set mtp.shortcut_moe: true."
        )
    if raw_name.startswith("mtp_linear."):
        return "model.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "model.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "model.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "model.norm_h." + raw_name.removeprefix("mtp_norm_h.")
    match = _MTP_LAYER_WEIGHT.match(raw_name)
    if match is None:
        return None
    layer_idx = layer_offset + int(match.group(1))
    subname = _map_ml5_layer_subname(match.group(2))
    return f"model.layers.{layer_idx}.{subname}"


def _shard_eagle_inputs(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end]
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size : end - hidden_size]
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., : end - hidden_size]), dim=-1
    )


class MistralLarge5MTPInputProjection(RowParallelLinear):
    """Project `[inputs_embeds, hidden_states]` -> `hidden_size`."""

    def forward(  # type: ignore[override]
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.input_is_parallel:
            proj_in = _shard_eagle_inputs(
                inputs_embeds, hidden_states, self.tp_rank, self.tp_size
            )
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + MoE/dense decoder block for ML5 MTP."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if getattr(config, "index_topk", None) is None:
            raise ValueError(
                "MistralLarge5MTP requires mtp.dsa with index_topk configured"
            )
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        # The shortcut reads the pre-attention residual, which
        # post_attention_layernorm may update in place.
        shortcut_in = residual.clone() if self.has_shortcut else None
        attn_out = self.self_attn(normed_attn)
        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)
class MistralLarge5MTPModel(nn.Module):
    """Inner model container for `MistralLarge5MTP` (shares target embeds/buffer)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        layer_offset: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_offset = layer_offset
        hidden_size = config.hidden_size

        # Placeholder replaced by `load_eagle_model` with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        norm_strategy = getattr(config, "mtp_norm_strategy", "eagle")
        self.norm_e: RMSNorm | None = None
        self.norm_h: RMSNorm | None = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(f"Unsupported ML5 MTP norm_strategy={norm_strategy!r}")

        self.eagle_linear = MistralLarge5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )

        topk = getattr(config, "index_topk", None)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.empty(
            max_tokens,
            topk if topk is not None else 1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): MistralLarge5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del positions
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.norm_e is not None:
            assert self.norm_h is not None
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)

        x = self.eagle_linear(inputs_embeds, hidden_states)
        residual: torch.Tensor | None = None
        for i in range(self.config.num_hidden_layers):
            layer = self.layers[str(self.layer_offset + i)]
            x, residual = layer(x, residual)
        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x


class MistralLarge5MTP(nn.Module, SupportsMultiModalEmbeddings):
    """vLLM-native sequential MTP drafter for ML5 Nano and Flash."""

    has_own_embed_tokens = False
    has_own_lm_head = False

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None, "ML5 MTP requires a speculative config"
        assert speculative_config.draft_model_config is not None, (
            "ML5 MTP requires a draft model config"
        )

        # Prefix shortlist changes logits.shape[-1] from full vocab to shortlist N,
        # which is valid ONLY when the speculator takes pure greedy_argmax over
        # compute_logits (never probabilistic draft_logits, watermarking, or
        # adaptive acceptance estimation).
        self._allow_draft_shortlist = (
            getattr(speculative_config, "draft_sample_method", None) != "probabilistic"
            and getattr(vllm_config, "watermark_config", None) is None
            and not getattr(speculative_config, "enable_adaptive_verification", False)
        )

        target_model_config = vllm_config.model_config
        target_quant_config = vllm_config.quant_config
        layer_offset = target_model_config.get_total_num_hidden_layers()

        draft_model_config = copy.copy(speculative_config.draft_model_config)
        draft_hf_config = draft_model_config.hf_config.get_text_config()
        draft_model_config.hf_config = draft_hf_config
        draft_model_config.hf_text_config = draft_hf_config
        # Draft prefill shares the target's SparseMQA metadata and indexer
        # prefill workspaces, so size them from the target's max_model_len.
        draft_model_config.max_model_len = target_model_config.max_model_len

        draft_quant_config = get_draft_quant_config(vllm_config)
        if draft_quant_config is not None:
            configure_quant_config(draft_quant_config, type(self))
            draft_load_config = (
                speculative_config.draft_load_config or vllm_config.load_config
            )
            exclude_ml5_draft_latent_projections_without_fp8_scales(
                draft_quant_config,
                draft_model_config,
                str(draft_load_config.load_format),
            )

        self.config = draft_hf_config
        self.quant_config = draft_quant_config
        self.layer_offset = layer_offset

        vllm_config.model_config = draft_model_config
        vllm_config.quant_config = draft_quant_config
        try:
            self.model = MistralLarge5MTPModel(
                vllm_config=vllm_config,
                config=draft_hf_config,
                layer_offset=layer_offset,
                prefix=maybe_prefix(prefix, "model"),
            )
        finally:
            vllm_config.model_config = target_model_config
            vllm_config.quant_config = target_quant_config

        # Unquantized placeholder replaced by `load_eagle_model` with target lm_head.
        self.lm_head = ParallelLMHead(
            draft_hf_config.vocab_size,
            draft_hf_config.hidden_size,
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            draft_hf_config.vocab_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
        handle_oov_mm_token: bool = False,
    ) -> torch.Tensor:
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def _resolve_draft_shortlist(self, full_n: int) -> int:
        """Resolve validated prefix shortlist row count (returns `full_n` if off)."""
        raw = os.environ.get("VLLM_MTP_DRAFT_SHORTLIST", "").strip()
        if not raw or raw == "0":
            return full_n
        try:
            req_n = int(raw)
        except ValueError:
            logger.warning(
                "Invalid VLLM_MTP_DRAFT_SHORTLIST=%r; using full vocab (%d).",
                raw,
                full_n,
            )
            return full_n
        if req_n >= full_n:
            return full_n
        if not getattr(self, "_allow_draft_shortlist", False):
            logger.warning(
                "VLLM_MTP_DRAFT_SHORTLIST=%d ignored because probabilistic draft "
                "sampling, watermarking, or adaptive verification requires full vocab.",
                req_n,
            )
            return full_n
        org_vocab = self.logits_processor.org_vocab_size
        if req_n < _MIN_DRAFT_SHORTLIST or req_n > org_vocab or req_n % 64 != 0:
            logger.warning(
                "VLLM_MTP_DRAFT_SHORTLIST=%d must be a multiple of 64 in "
                "[%d, %d]; using full vocab (%d).",
                req_n,
                _MIN_DRAFT_SHORTLIST,
                org_vocab,
                full_n,
            )
            return full_n
        return req_n

    def _draft_head_fast(self) -> tuple | None:
        """Build an optional quantized and/or prefix-shortlisted copy of the
        shared target `lm_head` for the MTP drafter.

        Controlled by:
          - `VLLM_MTP_DRAFT_HEAD`: `bf16` (default/unset), `mxfp8` (8-bit
            Marlin), `int4` / `int4_g32` / `int4_g64` / `int4_g128` (4-bit
            symmetric `uint4b8` Marlin with 6-point MSE scale search), or
            `int4_asym` / `int4_asym_g32` / `int4_asym_g64` (4-bit asymmetric
            `uint4` Marlin with group zero points).
          - `VLLM_MTP_DRAFT_SHORTLIST`: optional prefix row count (multiple of
            64 in `[1024, org_vocab_size]`); works orthogonally with `bf16`,
            `mxfp8`, and `int4*` when the speculator takes pure greedy argmax.
            In Mistral Tekken v15, `[0, N)` holds all 1,000 control tokens,
            all 256 raw bytes, and the top `N - 1256` BPE merges, so argmax
            over `[0, N)` needs zero index remapping.

        The drafter only proposes tokens and the target verifies every draft, so
        quantization/shortlisting cannot change the target's output distribution;
        only draft acceptance rate can move. Built once on first use (during the
        profile run, before KV-cache sizing and CUDA-graph capture).
        """
        packed = self.__dict__.get("_draft_head_packed")
        if packed is not None:
            return packed or None
        mode = os.environ.get("VLLM_MTP_DRAFT_HEAD", "").strip().lower()
        if mode in ("", "bf16"):
            mode = "bf16"
        if mode not in ("bf16", "mxfp8") and mode not in _INT4_MODES:
            logger.warning(
                "Unknown VLLM_MTP_DRAFT_HEAD=%r; the drafter keeps the shared head.",
                mode,
            )
            self.__dict__["_draft_head_packed"] = False
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        weight = getattr(self.lm_head, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.ndim != 2
            or weight.shape[1] % 128
            or weight.shape[0] % 64
            # A prefix shortlist names global vocab rows, which a vocab-parallel
            # shard does not hold; quantized copies of a shard are gathered.
            or (
                getattr(self.lm_head, "tp_size", 1) != 1
                and (mode == "bf16" or os.environ.get("VLLM_MTP_DRAFT_SHORTLIST", "").strip())
            )
            or getattr(self.lm_head, "bias", None) is not None
        ):
            if mode != "bf16" or os.environ.get("VLLM_MTP_DRAFT_SHORTLIST", "").strip():
                logger.warning(
                    "VLLM_MTP_DRAFT_HEAD=%s needs an unsharded BF16 CUDA head of "
                    "[64n, 128k] without bias; the drafter keeps the shared head.",
                    mode,
                )
            self.__dict__["_draft_head_packed"] = False
            return None

        full_n, k = weight.shape
        n = self._resolve_draft_shortlist(full_n)
        out_vocab = min(n, self.logits_processor.org_vocab_size)
        if mode == "bf16":
            if n == full_n:
                self.__dict__["_draft_head_packed"] = False
                return None
            # Zero-copy prefix slice of the target BF16 head (0 extra VRAM).
            packed = ("bf16", weight[:n], None, None, n, k, out_vocab, None)
            self.__dict__["_draft_head_packed"] = packed
            logger.info(
                "MTP drafter reads a BF16 prefix shortlist (%d / %d rows, 0.00 GiB extra).",
                n,
                full_n,
            )
            return packed

        weight_src = weight[:n]

        if mode == "mxfp8":
            from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
                apply_mxfp8_marlin_linear,
                prepare_mxfp8_layer_for_marlin,
            )
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                _mxfp8_e4m3_quantize_torch,
            )

            with torch.no_grad():
                values = torch.empty(
                    n, k, dtype=torch.float8_e4m3fn, device=weight.device
                )
                scales = torch.empty(
                    n, k // 32, dtype=torch.uint8, device=weight.device
                )
                for start in range(0, n, 16384):
                    end = min(start + 16384, n)
                    rows = slice(start, end)
                    values[rows], block_scales = _mxfp8_e4m3_quantize_torch(
                        weight_src[rows]
                    )
                    scales[rows] = block_scales.view(-1, k // 32)
                holder = nn.Module()
                holder.weight = nn.Parameter(values, requires_grad=False)
                holder.weight_scale = nn.Parameter(scales, requires_grad=False)
                holder.input_size_per_partition = k
                holder.output_size_per_partition = n
                prepare_mxfp8_layer_for_marlin(holder)
                packed = (
                    "mxfp8",
                    holder.weight.data,
                    holder.weight_scale.data,
                    None,
                    n,
                    k,
                    out_vocab,
                    apply_mxfp8_marlin_linear,
                )
            del values, scales, holder
            torch.cuda.empty_cache()
            self.__dict__["_draft_head_packed"] = packed
            logger.info(
                "MTP drafter reads an MXFP8 copy of the output head (%d / %d x %d, %.2f GiB).",
                n,
                full_n,
                k,
                (packed[1].nbytes + packed[2].nbytes) / 2**30,
            )
            return packed

        # 4-bit Marlin path: uint4b8 (symmetric, no zp) or uint4 (asymmetric + zp).
        group_size, has_zp = _INT4_MODES[mode]
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            apply_gptq_marlin_linear,
            marlin_permute_scales,
            marlin_zero_points,
        )
        from vllm.scalar_type import scalar_types

        wtype = scalar_types.uint4 if has_zp else scalar_types.uint4b8
        num_groups = k // group_size
        with torch.no_grad():
            qweight_nk = torch.empty((n, k // 8), dtype=torch.int32, device=weight.device)
            scales_ng = torch.empty(
                (n, num_groups), dtype=torch.bfloat16, device=weight.device
            )
            zp_ng = (
                torch.empty((n, num_groups), dtype=torch.int32, device=weight.device)
                if has_zp
                else None
            )
            for start in range(0, n, 16384):
                end = min(start + 16384, n)
                rows = slice(start, end)
                if has_zp:
                    assert zp_ng is not None
                    qweight_nk[rows], scales_ng[rows], zp_ng[rows] = (
                        _quantize_chunk_uint4_asym(weight_src[rows], group_size)
                    )
                else:
                    qweight_nk[rows], scales_ng[rows] = _quantize_chunk_uint4b8(
                        weight_src[rows], group_size
                    )
            qweight_kn = qweight_nk.T.contiguous()
            del qweight_nk
            marlin_qweight = ops.gptq_marlin_repack(
                b_q_weight=qweight_kn,
                size_k=k,
                size_n=n,
                num_bits=4,
            )
            del qweight_kn
            marlin_scales = marlin_permute_scales(
                s=scales_ng.T.contiguous(),
                size_k=k,
                size_n=n,
                group_size=group_size,
            )
            del scales_ng
            marlin_zp: torch.Tensor | None = None
            if has_zp:
                assert zp_ng is not None
                marlin_zp = marlin_zero_points(
                    zp_ng.T.contiguous(), num_groups, n, num_bits=4
                )
                del zp_ng
            packed = (
                "int4",
                marlin_qweight,
                marlin_scales,
                marlin_zp,
                n,
                k,
                out_vocab,
                (apply_gptq_marlin_linear, wtype),
            )
        torch.cuda.empty_cache()
        self.__dict__["_draft_head_packed"] = packed
        nbytes = (
            marlin_qweight.nbytes
            + marlin_scales.nbytes
            + (marlin_zp.nbytes if marlin_zp is not None else 0)
        )
        logger.info(
            "MTP drafter reads a %s (g=%d, %s) Marlin copy of the output head "
            "(%d / %d x %d, %.2f GiB).",
            mode,
            group_size,
            str(wtype),
            n,
            full_n,
            k,
            nbytes / 2**30,
        )
        return packed

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        packed = self._draft_head_fast()
        if (
            packed is not None
            and hidden_states.dtype == torch.bfloat16
            and self.logits_processor.soft_cap is None
            and self.logits_processor.scale == 1.0
            and not self.logits_processor.logits_as_input
        ):
            kind, weight, scale, zp, n, k, out_vocab, fn = packed
            if kind == "bf16":
                logits = F.linear(hidden_states, weight)
            elif kind == "mxfp8":
                logits = fn(hidden_states, weight, scale, None, n, k)
            else:
                apply_int4, wtype = fn
                logits = apply_int4(hidden_states, weight, scale, zp, None, wtype, n, k)
            if getattr(self.lm_head, "tp_size", 1) != 1:
                # Each rank holds a vocab shard of the copy; drafting needs the
                # full row, gathered the same way as the target logits.
                logits = self.logits_processor._gather_logits(logits)
                if logits is None:
                    return None
                return logits[..., : self.logits_processor.org_vocab_size]
            return logits[..., :out_vocab]
        return self.logits_processor(self.lm_head, hidden_states)

    def is_checkpoint_tensor_used(self, name: str) -> bool:
        return name.startswith("mtp_")

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for i in range(self.config.num_hidden_layers):
            attn = f"model.layers.{self.layer_offset + i}.self_attn"
            stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
            stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
            stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
            stacked[f"{attn}.indexer.wk."] = (f"{attn}.indexer.wk_weights_proj.", 0)
            stacked[f"{attn}.indexer.weights_proj."] = (
                f"{attn}.indexer.wk_weights_proj.",
                1,
            )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if hasattr(weights, "filtered"):
            mtp_weights = weights.filtered(self.is_checkpoint_tensor_used)
        else:
            mtp_weights = (
                (name, w) for name, w in weights if self.is_checkpoint_tensor_used(name)
            )
        latent_shortcut = bool(getattr(self.config, "latent_moe_shortcut", False))
        prepared = prepare_ml5_weights(
            self,
            self.packed_modules_mapping,
            mtp_weights,
            lambda raw_name: map_ml5_mtp_weight_name(
                raw_name, self.layer_offset, latent_moe_shortcut=latent_shortcut
            ),
        )
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(prepared, mapper=self._packed_weights_mapper())
        # embed_tokens and lm_head are shared from the target by `load_eagle_model`.
        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}
