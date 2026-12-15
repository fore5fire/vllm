# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for model weight offloading."""

import warnings
from typing import Literal

from pydantic import Field, model_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors

OffloadBackend = Literal["auto", "uva", "prefetch"]


@config
class UVAOffloadConfig:
    """Configuration for UVA (Unified Virtual Addressing) CPU offloading.

    Uses zero-copy access from CPU-pinned memory. Simple but requires
    fast CPU-GPU interconnect.
    """

    cpu_offload_gb: float = Field(default=0, ge=0)
    """The space in GiB to offload to CPU, per GPU. Default is 0, which means
    no offloading. Intuitively, this argument can be seen as a virtual way to
    increase the GPU memory size. For example, if you have one 24 GB GPU and
    set this to 10, virtually you can think of it as a 34 GB GPU. Then you can
    load a 13B model with BF16 weight, which requires at least 26GB GPU memory.
    Note that this requires fast CPU-GPU interconnect, as part of the model is
    loaded from CPU memory to GPU memory on the fly in each model forward pass.
    This uses UVA (Unified Virtual Addressing) for zero-copy access.
    """

    cpu_offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for CPU offloading.
    Unmatched parameters are not offloaded. If this set is empty, parameters
    are offloaded non-selectively until the memory limit defined by
    `cpu_offload_gb` is reached.
    Examples:
        - For parameter name "mlp.experts.w2_weight":
            - "experts" or "experts.w2_weight" will match.
            - "expert" or "w2" will NOT match (must be exact segments).
    This allows distinguishing parameters like "w2_weight" and "w2_weight_scale".
    """

    moe_expert_rankings: str | None = None
    """Path to a routed-expert counts file (the JSON `moe_route_counts_path`
    writes). With `moe_expert_offload_gb` > 0, the globally least-routed
    (layer, expert) pairs are kept in pinned host memory and read over the
    interconnect, while every other routed expert stays in GPU memory; each MoE
    layer then runs its experts as two banks, one per memory. Ranking by
    expert rather than by whole parameter keeps the experts most tokens use on
    the GPU for the same GPU memory saving. Without it, `moe_expert_offload_gb`
    takes the same number of experts from every layer, by expert id, which
    only suits a first run that writes counts. Supported for MXFP4 routed
    experts on the Marlin MoE kernel (DeepSeek-V4.1 on SM80/SM90); draft
    (MTP / DSpark) layers always stay on the GPU. Routed experts placed this
    way must not also match `cpu_offload_params`."""

    moe_expert_rank_decode: bool | None = None
    """Rank experts by their decode-step counts (`decode_layers` of the
    counts file) instead of all steps. None: when `moe_expert_stage_tokens`
    is set, since staged prefill steps read the host experts once per layer
    and only decode routing then costs interconnect reads per token."""

    moe_expert_offload_gb: float = Field(default=0, ge=0)
    """GiB of routed-expert weights (with their scales) per GPU to keep in
    pinned host memory, chosen by `moe_expert_rankings`. Separate from
    `cpu_offload_gb`, which still applies to the parameters
    `cpu_offload_params` selects."""

    moe_expert_min_gpu: int = Field(default=64, ge=1)
    """Fewest routed experts of each MoE layer that stay in GPU memory when
    `moe_expert_offload_gb` places experts, however rarely they are routed: a
    ranking taken from little traffic must not empty a layer."""

    moe_expert_stage_tokens: int = Field(default=0, ge=0)
    """Steps with at least this many tokens copy each layer's host-resident
    experts into a GPU buffer once and run them from there, instead of
    reading them over the interconnect for every block of tokens. The buffer
    is one layer's host-resident experts, allocated for the duration of the
    layer. Never used while a CUDA graph is captured. 0 disables it."""

    moe_route_counts_path: str | None = None
    """Write, per MoE layer, how many times each routed expert was selected
    while serving, to this JSON file (TP rank 0 writes; ranks route alike).
    Counts accumulate on the GPU, also inside CUDA graphs, and are read back
    every `moe_route_counts_interval_s` seconds and at shutdown. Decode steps
    (no request scheduling more than 1 + num_speculative_tokens tokens) are
    also counted on their own. The file is the input `moe_expert_rankings`
    takes."""

    moe_route_counts_interval_s: float = Field(default=60.0, gt=0)
    """Seconds between writes of `moe_route_counts_path`."""


@config
class PrefetchOffloadConfig:
    """Configuration for prefetch-based CPU offloading.

    Groups layers and uses async H2D prefetch to hide transfer latency.
    """

    offload_group_size: int = Field(default=0, ge=0)
    """Group every N layers together. Offload last `offload_num_in_group`
    layers of each group. Default is 0 (disabled).
    Example: group_size=8, num_in_group=2 offloads layers 6,7,14,15,22,23,...
    Unlike cpu_offload_gb, this uses explicit async prefetching to hide transfer
    latency.
    """

    offload_num_in_group: int = Field(default=1, ge=1)
    """Number of layers to offload per group.
    Must be <= offload_group_size. Default is 1."""

    offload_prefetch_step: int = Field(default=1, ge=0)
    """Number of layers to prefetch ahead.
    Higher values hide more latency but use more GPU memory. Default is 1."""

    offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for prefetch offloading.
    Unmatched parameters are not offloaded. If this set is empty, ALL
    parameters of each offloaded layer are offloaded.
    Uses segment matching: "w13_weight" matches "mlp.experts.w13_weight"
    but not "mlp.experts.w13_weight_scale".
    """


@config
class OffloadConfig:
    """Configuration for model weight offloading to reduce GPU memory usage."""

    offload_backend: OffloadBackend = "auto"
    """The backend for weight offloading. Options:
    - "auto": Selects based on which sub-config has non-default values
      (prefetch if offload_group_size > 0, uva if cpu_offload_gb > 0).
    - "uva": UVA (Unified Virtual Addressing) zero-copy offloading.
    - "prefetch": Async prefetch with group-based layer offloading.
    """

    uva: UVAOffloadConfig = Field(default_factory=UVAOffloadConfig)
    """Parameters for UVA offloading backend."""

    prefetch: PrefetchOffloadConfig = Field(default_factory=PrefetchOffloadConfig)
    """Parameters for prefetch offloading backend."""

    @model_validator(mode="after")
    def validate_offload_config(self) -> "OffloadConfig":
        """Validate offload configuration constraints."""
        if self.offload_backend == "prefetch" or self.prefetch.offload_group_size > 0:
            if self.prefetch.offload_num_in_group > self.prefetch.offload_group_size:
                raise ValueError(
                    f"offload_num_in_group ({self.prefetch.offload_num_in_group})"
                    f" must be <= offload_group_size"
                    f" ({self.prefetch.offload_group_size})"
                )
            if self.prefetch.offload_prefetch_step < 1:
                raise ValueError(
                    f"offload_prefetch_step"
                    f" ({self.prefetch.offload_prefetch_step})"
                    f" must be >= 1 when prefetch offloading is enabled"
                    f" (offload_group_size > 0)"
                )

        # Warn if both backends have non-default values
        uva_active = self.uva.cpu_offload_gb > 0
        prefetch_active = self.prefetch.offload_group_size > 0
        if self.offload_backend == "uva" and prefetch_active:
            warnings.warn(
                "Prefetch offload fields are set but offload_backend='uva'. "
                "Prefetch settings will be ignored.",
                stacklevel=2,
            )
        elif self.offload_backend == "prefetch" and uva_active:
            warnings.warn(
                "UVA offload fields are set but offload_backend='prefetch'. "
                "UVA settings will be ignored.",
                stacklevel=2,
            )
        elif self.offload_backend == "auto" and uva_active and prefetch_active:
            warnings.warn(
                "Both UVA and prefetch offload fields are set with "
                "offload_backend='auto'. Prefetch backend will be selected. "
                "Set offload_backend explicitly to suppress this warning.",
                stacklevel=2,
            )
        return self

    def compile_factors(self) -> CompileFactors:
        """Provide a hash that uniquely identifies all the offload configs.

        All fields are included because PrefetchOffloader patches module
        forwards and inserts custom ops (wait_prefetch, start_prefetch)
        into the computation graph. Changing any offload setting can
        alter which layers are hooked and how prefetch indices are
        computed, so the compilation cache must distinguish them.
        """
        return get_compile_factors(self, ignored_factors=set())
