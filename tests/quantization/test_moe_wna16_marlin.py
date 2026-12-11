# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoeWNA16 (GPTQ / AutoRound packing) to Marlin MoE weight conversion.

The conversion is checked by value: a random symmetric int4 checkpoint goes
through the real TP-sharding weight loader and the Marlin post-processing, the
Marlin tiles and scale permutation are inverted, and the dequantized result
must equal the dequantized checkpoint slice of that rank.

On CPU `gptq_marlin_repack` is replaced by the Python reference packer
(`marlin_weights`), which tests/kernels/quantization/test_marlin_gemm.py holds
the CUDA op to. The `cuda` parametrization runs the op itself.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm._custom_ops as ops
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.oracle import int_wna16
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    WNA16MoEBackend,
    _backend_incompatibility_reason,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization import moe_wna16
from vllm.model_executor.layers.quantization.moe_wna16 import (
    MoeWNA16Config,
    MoeWNA16Method,
    moe_wna16_partition_group_size,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    GPTQ_MARLIN_TILE,
    get_scale_perms,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
    get_weight_perm,
    marlin_weights,
)
from vllm.platforms import current_platform

NUM_BITS = 4
PACK_FACTOR = 32 // NUM_BITS
CHECKPOINT_GROUP_SIZE = 128
NUM_EXPERTS = 3

_HAS_MARLIN_CUDA = (
    current_platform.is_cuda() and current_platform.has_device_capability((7, 5))
)


def _moe_wna16_config(has_zp: bool = False) -> MoeWNA16Config:
    return MoeWNA16Config(
        linear_quant_method="gptq",
        weight_bits=NUM_BITS,
        group_size=CHECKPOINT_GROUP_SIZE,
        has_zp=has_zp,
        lm_head_quantized=False,
        modules_to_not_convert=None,
        full_config={},
    )


def _moe_config(hidden: int, intermediate: int, tp_size: int, tp_rank: int = 0):
    config = make_dummy_moe_config(
        num_experts=NUM_EXPERTS,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        experts_per_token=2,
    )
    config.routing_method = RoutingMethodType.RenormalizeNaive
    config.moe_parallel_config.tp_size = tp_size
    config.moe_parallel_config.tp_rank = tp_rank
    config.intermediate_size_per_partition = intermediate // tp_size
    config.intermediate_size_per_partition_unpadded = intermediate // tp_size
    return config


def _gptq_pack(q: torch.Tensor) -> torch.Tensor:
    """`[K, N]` uint4 values to the GPTQ / AutoRound `[K // 8, N]` int32
    qweight: value `k` sits at bit `4 * (k % 8)` of word `k // 8`."""
    values = q.numpy().astype(np.uint32)
    packed = np.zeros(
        (values.shape[0] // PACK_FACTOR, values.shape[1]), dtype=np.uint32
    )
    for i in range(PACK_FACTOR):
        packed |= values[i::PACK_FACTOR] << (NUM_BITS * i)
    return torch.from_numpy(packed.astype(np.int32))


def _gptq_unpack(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of `_gptq_pack`."""
    shifts = (torch.arange(PACK_FACTOR, dtype=torch.int32) * NUM_BITS).view(1, -1, 1)
    nibbles = (packed.unsqueeze(1) >> shifts) & 0xF  # [K // 8, 8, N]
    return nibbles.reshape(-1, packed.shape[1])


def _reference_gptq_marlin_moe_repack(
    b_q_weight: torch.Tensor, size_k: int, size_n: int, num_bits: int
) -> torch.Tensor:
    perm = get_weight_perm(num_bits)
    return torch.stack(
        [
            marlin_weights(_gptq_unpack(packed), size_k, size_n, num_bits, perm)
            for packed in b_q_weight
        ]
    )


def _marlin_unpack(marlin_q: torch.Tensor, size_k: int, size_n: int) -> torch.Tensor:
    """Inverse of `marlin_weights`: Marlin tiles back to `[K, N]` uint4."""
    tile = GPTQ_MARLIN_TILE
    assert marlin_q.shape == (size_k // tile, size_n * tile // PACK_FACTOR)
    shifts = torch.arange(PACK_FACTOR, dtype=torch.int32) * NUM_BITS
    permuted = ((marlin_q.unsqueeze(-1) >> shifts) & 0xF).reshape(
        size_k // tile, size_n * tile
    )
    perm = get_weight_perm(NUM_BITS)
    tiles = torch.empty_like(permuted).reshape(-1, perm.numel())
    tiles[:, perm] = permuted.reshape(-1, perm.numel())
    return (
        tiles.reshape(size_k // tile, size_n // tile, tile, tile)
        .permute(0, 2, 1, 3)
        .reshape(size_k, size_n)
    )


def _marlin_unpermute_scales(
    scales: torch.Tensor, size_k: int, group_size: int
) -> torch.Tensor:
    """Inverse of `marlin_permute_scales` for `[K // group_size, N]` scales."""
    scale_perm, scale_perm_single = get_scale_perms()
    perm = scale_perm if group_size < size_k else scale_perm_single
    permuted = scales.reshape(-1, len(perm))
    restored = torch.empty_like(permuted)
    restored[:, perm] = permuted
    return restored.reshape(scales.shape)


def _dequantize(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """`[K, N]` uint4 and `[K // group, N]` scales to float weights, with the
    symmetric offset `2 ** (bits - 1)` both kernels apply."""
    group_size = q.shape[0] // scales.shape[0]
    return (q.float() - 8) * scales.float().repeat_interleave(group_size, dim=0)


def _dequantize_marlin(
    marlin_q: torch.Tensor,
    marlin_scales: torch.Tensor,
    size_k: int,
    size_n: int,
    group_size: int,
) -> torch.Tensor:
    assert marlin_scales.shape == (size_k // group_size, size_n)
    return _dequantize(
        _marlin_unpack(marlin_q.cpu(), size_k, size_n),
        _marlin_unpermute_scales(marlin_scales.cpu(), size_k, group_size),
    )


def _random_projection(
    generator: torch.Generator, size_k: int, size_n: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One expert projection as the checkpoint stores it (qweight, scales) and
    its `[K, N]` dequantized reference."""
    q = torch.randint(0, 16, (size_k, size_n), generator=generator)
    # Multiples of 1/64 below 2 are exact in float16 and bfloat16, so the
    # parameter dtype cannot blur the comparison.
    scales = (
        torch.randint(
            32, 128, (size_k // CHECKPOINT_GROUP_SIZE, size_n), generator=generator
        ).to(torch.float16)
        / 64
    )
    return _gptq_pack(q), scales, _dequantize(q, scales)


def _make_layer(
    monkeypatch, hidden: int, intermediate: int, tp_size: int, tp_rank: int, device
) -> RoutedExperts:
    monkeypatch.setattr(
        moe_wna16,
        "select_wna16_moe_backend",
        lambda **kwargs: (WNA16MoEBackend.MARLIN, MarlinExperts),
    )
    # The repack is under test, not the kernel construction that follows it.
    monkeypatch.setattr(MoeWNA16Method, "_setup_kernel", lambda self, layer: None)
    monkeypatch.setattr(
        moe_wna16, "get_tp_group", lambda: SimpleNamespace(device=torch.device(device))
    )
    monkeypatch.setattr(moe_wna16, "get_tensor_model_parallel_rank", lambda: tp_rank)
    layer = RoutedExperts(
        "model.layers.0.mlp.experts",
        torch.bfloat16,
        _moe_config(hidden, intermediate, tp_size, tp_rank),
        _moe_wna16_config(),
        expert_map_manager=SimpleNamespace(
            local_num_experts=NUM_EXPERTS,
            num_fused_shared_experts=0,
            placement_strategy="linear",
            expert_map=None,
            expert_mask=None,
            routing_tables=None,
            map_global_to_local=lambda index: index,
        ),
    )
    return layer.to(device)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not _HAS_MARLIN_CUDA, reason="Marlin needs CUDA with capability >= 7.5"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    ("hidden", "intermediate", "tp_size"),
    [
        # Qwen3.8-Flash-Next at TP=2: a 128-wide group straddles the shard.
        (2560, 640, 2),
        (2560, 640, 1),
        # A single group along w2's K, which takes the per-column scale order.
        (256, 256, 2),
    ],
)
@pytest.mark.parametrize("chunk_bytes", [1, 32 << 20])
def test_moe_wna16_marlin_matches_checkpoint(
    monkeypatch, device, hidden, intermediate, tp_size, chunk_bytes
):
    if device == "cpu":
        monkeypatch.setattr(
            ops, "gptq_marlin_moe_repack", _reference_gptq_marlin_moe_repack
        )
    # One byte forces one expert per chunk; the default takes them all at once.
    monkeypatch.setattr(int_wna16, "_MOE_WNA16_MARLIN_REPACK_CHUNK_BYTES", chunk_bytes)

    generator = torch.Generator().manual_seed(0)
    # shard id -> per-expert (qweight, scales, dequantized [K, N])
    checkpoint = {
        "w1": [
            _random_projection(generator, hidden, intermediate)
            for _ in range(NUM_EXPERTS)
        ],
        "w3": [
            _random_projection(generator, hidden, intermediate)
            for _ in range(NUM_EXPERTS)
        ],
        "w2": [
            _random_projection(generator, intermediate, hidden)
            for _ in range(NUM_EXPERTS)
        ],
    }
    shard = intermediate // tp_size
    expected_group_size, _ = moe_wna16_partition_group_size(
        CHECKPOINT_GROUP_SIZE, shard, hidden
    )

    for tp_rank in range(tp_size):
        layer = _make_layer(monkeypatch, hidden, intermediate, tp_size, tp_rank, device)
        assert layer.group_size == expected_group_size
        for shard_id, projections in checkpoint.items():
            prefix = "w2" if shard_id == "w2" else "w13"
            for expert, (qweight, scales, _) in enumerate(projections):
                for suffix, tensor in (("qweight", qweight), ("scales", scales)):
                    name = f"{prefix}_{suffix}"
                    param = getattr(layer, name)
                    assert param.weight_loader(
                        param, tensor, name, shard_id, expert, return_success=True
                    )

        params = {
            name: getattr(layer, name)
            for name in ("w13_qweight", "w2_qweight", "w13_scales", "w2_scales")
        }
        addresses = {name: param.data_ptr() for name, param in params.items()}
        sizes = {
            name: param.numel() * param.element_size() for name, param in params.items()
        }

        layer.quant_method.process_weights_after_loading(layer)

        # The loaded storage is reused: nothing the size of a layer is
        # allocated, and a host-resident (UVA) parameter stays offloaded.
        for name, param in params.items():
            assert getattr(layer, name) is param
            assert param.data_ptr() == addresses[name]
            assert param.numel() * param.element_size() == sizes[name]

        tile = GPTQ_MARLIN_TILE
        assert layer.w13_qweight.dtype == torch.int32
        assert layer.w13_qweight.shape == (
            NUM_EXPERTS,
            hidden // tile,
            2 * shard * tile // PACK_FACTOR,
        )
        assert layer.w2_qweight.shape == (
            NUM_EXPERTS,
            shard // tile,
            hidden * tile // PACK_FACTOR,
        )
        assert layer.w13_weight is layer.w13_qweight
        assert layer.w2_weight is layer.w2_qweight

        rank_slice = slice(tp_rank * shard, (tp_rank + 1) * shard)
        for expert in range(NUM_EXPERTS):
            w13 = _dequantize_marlin(
                layer.w13_qweight[expert],
                layer.w13_scales[expert],
                size_k=hidden,
                size_n=2 * shard,
                group_size=layer.group_size,
            )
            # gate_up_proj is column parallel: the rank owns output channels.
            expected_w13 = torch.cat(
                [
                    checkpoint["w1"][expert][2][:, rank_slice],
                    checkpoint["w3"][expert][2][:, rank_slice],
                ],
                dim=1,
            )
            assert torch.equal(w13, expected_w13)

            w2 = _dequantize_marlin(
                layer.w2_qweight[expert],
                layer.w2_scales[expert],
                size_k=shard,
                size_n=hidden,
                group_size=layer.group_size,
            )
            # down_proj is row parallel: the rank owns input channels, which is
            # the axis the quantization groups run along.
            assert torch.equal(w2, checkpoint["w2"][expert][2][rank_slice])


@pytest.mark.parametrize(
    ("group_size", "intermediate_per_partition", "hidden", "expected"),
    [
        (128, 320, 2560, (64, 2)),
        (128, 640, 2560, (128, 1)),
        (128, 160, 2560, (32, 4)),
        (-1, 320, 2560, (-1, 1)),
    ],
)
def test_moe_wna16_partition_group_size(
    group_size, intermediate_per_partition, hidden, expected
):
    assert (
        moe_wna16_partition_group_size(group_size, intermediate_per_partition, hidden)
        == expected
    )


@pytest.mark.skipif(
    current_platform.is_rocm(),
    reason="check_moe_marlin_supports_config rejects every config on ROCm",
)
@pytest.mark.parametrize(
    "backend",
    [
        WNA16MoEBackend.MARLIN,
        WNA16MoEBackend.BATCHED_MARLIN,
        WNA16MoEBackend.TRITON,
    ],
)
def test_wna16_oracle_accepts_moe_wna16_with_group_straddling_tp_shard(backend):
    reason = _backend_incompatibility_reason(
        backend=backend,
        moe_config=_moe_config(hidden=2560, intermediate=640, tp_size=2),
        quant_config=_moe_wna16_config(),
        may_have_zp=False,
        may_have_bias=False,
        allow_tile_padding=False,
    )

    assert reason is None


@pytest.mark.parametrize(
    ("hidden", "intermediate", "has_zp", "expected"),
    [
        (2560, 640, True, "symmetric"),
        # No Marlin group size divides the 1250-wide shard.
        (2560, 2500, False, "Marlin not supported"),
        # The shard would need tile padding, which cannot be repacked in place.
        (2560, 96, False, "Marlin not supported"),
    ],
)
def test_wna16_oracle_rejects_moe_wna16_marlin(hidden, intermediate, has_zp, expected):
    reason = _backend_incompatibility_reason(
        backend=WNA16MoEBackend.MARLIN,
        moe_config=_moe_config(hidden, intermediate, tp_size=2),
        quant_config=_moe_wna16_config(has_zp=has_zp),
        may_have_zp=has_zp,
        may_have_bias=False,
        allow_tile_padding=False,
    )

    assert reason is not None
    assert expected in reason
