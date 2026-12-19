# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the fractional_q4 / q4_zpf16_a8 math: the kernel weight
layout and the integer reformulations the kernels compute, against Meta's
reference (dequantize to BF16, BF16 linear of the fake-quantized activation).

Real layer weights are used when FRACTIONAL_Q4_CHECKPOINT points at a Muse
Glimmer 1.5 INT4 checkpoint; synthetic ones otherwise.
"""

import json
import os
from pathlib import Path

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8.q4_zpf16_a8_quantized_gemm import (  # noqa: E501
    pack_q4_zpf16_linear,
)

GS = 256
CKPT = os.environ.get("FRACTIONAL_Q4_CHECKPOINT")


def _unpack(qdata):
    n = qdata.shape[0]
    return torch.stack((qdata & 15, qdata >> 4), -1).reshape(n, -1)


def _real_weight(name, rows):
    from safetensors import safe_open

    index = json.loads((Path(CKPT) / "model.safetensors.index.json").read_text())
    out = []
    for suffix in ("weight_packed", "weight_scale", "weight_offset"):
        key = f"{name}.{suffix}"
        with safe_open(Path(CKPT) / index["weight_map"][key], "pt") as f:
            out.append(f.get_slice(key)[:rows])
    return out


def _synthetic_weight(n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    qdata = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    scale = (torch.rand(n, k // GS, generator=g) * 2e-3 + 1e-4).half()
    offset = (-7.5 + torch.randn(n, k // GS, generator=g) * 0.7).half()
    return qdata, scale, offset


WEIGHTS = [
    ("model.language_model.layers.0.self_attn.q_proj", 256, 6656),
    ("model.language_model.layers.3.self_attn.o_proj", 256, 4096),
    ("model.language_model.layers.10.mlp.gate_proj", 256, 6656),
    ("model.language_model.layers.51.mlp.down_proj", 128, 19968),
    ("lm_head", 128, 6656),
]


def _weight(name, rows, k):
    if CKPT:
        return _real_weight(name, rows)
    return _synthetic_weight(rows, k, seed=hash(name) % 1000)


def ref_act_quant(x):
    """Meta's quantize_per_token_int8 (torchao_8da4w_reference.py)."""
    x = x.bfloat16().float()
    scale = (x.abs().amax(-1, keepdim=True) * (1 / 127)).clamp_min(2**-24)
    scale = scale.half().float()
    return (x / scale).round().clamp(-127, 127), scale


def kernel_act_quant(x):
    """The int8_act_quant kernel's arithmetic, in FP32 tensors: reciprocal
    multiply, then the exact residual fixes ties and off-by-ones."""
    x = x.bfloat16().float()
    amax = x.abs().amax(-1, keepdim=True)
    scale = torch.clamp_min(amax * torch.tensor(1 / 127, dtype=torch.float32), 2**-24)
    scale = scale.half().float()
    inv = 1.0 / scale
    q = torch.round(x * inv)
    r = 2.0 * (x - q * scale)
    odd = torch.round(0.5 * q) != 0.5 * q
    q = q + ((r > scale) | ((r == scale) & odd)).float()
    q = q - ((r < -scale) | ((r == -scale) & odd)).float()
    return q.clamp(-127, 127), scale


def _activations(m, k, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, k, generator=g) * 0.5
    # A few outlier channels, as in real residual streams.
    x[:, :: max(1, k // 17)] *= 20
    x[1::3] += 0.3  # rows with a large mean exercise the cancelling sums
    return x.bfloat16()


def test_pack_layout_roundtrip():
    qdata, _, _ = _synthetic_weight(64, 1024)
    packed = pack_q4_zpf16_linear(qdata)
    codes = _unpack(qdata).reshape(64, -1, GS)
    lo = (packed & 15).reshape(64, -1, 128)
    hi = (packed >> 4).reshape(64, -1, 128)
    assert torch.equal(lo, codes[..., :128])
    assert torch.equal(hi, codes[..., 128:])


@pytest.mark.parametrize("k", [256, 2048, 6656, 9984, 19968])
def test_act_quant_matches_reference(k):
    x = _activations(37, k)
    # Rows that hit exact ties after scaling.
    x[0, :8] = torch.tensor([0.5, 1.5, -2.5, 127.0, -127.0, 63.5, 0.0, 3.0]).bfloat16()
    q_ref, s_ref = ref_act_quant(x)
    q, s = kernel_act_quant(x)
    assert torch.equal(s, s_ref)
    assert torch.equal(q, q_ref)


@pytest.mark.parametrize("name,rows,k", WEIGHTS)
def test_integer_forms_match_reference(name, rows, k):
    qdata, scale, offset = _weight(name, rows, k)
    n = qdata.shape[0]
    g = k // GS
    x = _activations(9, k)
    a, a_scale = ref_act_quant(x)

    codes = _unpack(qdata).reshape(n, g, GS)

    # Kernel layout: the nibble halves of each 256-block multiply the block's
    # two activation halves; the integer dot is the canonical one.
    packed = pack_q4_zpf16_linear(qdata).reshape(n, g, 128)
    a_blocks = a.reshape(-1, g, GS)
    dot_layout = torch.einsum(
        "ngj,mgj->mng", (packed & 15).double(), a_blocks[..., :128].double()
    ) + torch.einsum(
        "ngj,mgj->mng", (packed >> 4).double(), a_blocks[..., 128:].double()
    )
    dot = torch.einsum("ngj,mgj->mng", codes.double(), a_blocks.double())
    assert torch.equal(dot_layout, dot)
    # |dot| < 2^22: exact through the 0x4B400000 magic-number conversion.
    assert dot.abs().max() < 2**22
    centered = torch.einsum(
        "ngj,mgj->mng", 16.0 * (codes.double() - 8), a_blocks.double()
    )
    assert centered.abs().max() < 2**22

    asum = a_blocks.double().sum(-1)  # [M, G]
    s = scale.double()[None]
    o = offset.double()[None]
    # Small-M / GEMV form.
    y_int = a_scale.double() * ((dot + o * asum[:, None]) * s).sum(-1)
    # Prefill form (codes centered at 8, factor 16 folded into the scale).
    y_cent = (
        a_scale.double()
        / 16
        * ((s * (16 * o + 128)) * asum[:, None] + s * centered).sum(-1)
    )
    torch.testing.assert_close(y_cent, y_int, rtol=1e-12, atol=1e-12)

    # Meta's reference: BF16 weight, BF16 fake-quantized activation, BF16 out.
    w32 = (codes.float() + offset.float()[..., None]) * scale.float()[..., None]
    w32 = w32.reshape(n, k)
    y_ref = torch.nn.functional.linear((a * a_scale).bfloat16(), w32.bfloat16())
    # The kernels skip the reference's BF16 roundings of the weight and of the
    # dequantized activation (2^-9 relative each), so they agree within those
    # on the summed magnitudes, plus the output rounding.
    mag = a_scale.double() * (a.abs().double() @ w32.abs().double().T)
    err = (y_int - y_ref.double()).abs()
    assert (err <= 2**-8 * mag + 2**-8 * y_ref.double().abs()).all(), err.max()


def test_embedding_dequant_matches_spec():
    qdata, scale, offset = _weight("model.language_model.embed_tokens", 16, 6656)
    n = qdata.shape[0]
    q = _unpack(qdata)
    ref = (
        (
            (q.float().view(n, -1, GS) + offset.float()[..., None])
            * scale.float()[..., None]
        )
        .view(n, -1)
        .to(torch.bfloat16)
    )

    from vllm.model_executor.layers.quantization.fractional_q4 import (
        FractionalQ4EmbeddingMethod,
    )

    layer = torch.nn.Module()
    layer.weight_packed, layer.weight_scale, layer.weight_offset = qdata, scale, offset
    ids = torch.tensor([[3, 0, 15], [7, 7, 1]])
    out = FractionalQ4EmbeddingMethod().embedding(layer, ids)
    assert torch.equal(out, ref[ids])
