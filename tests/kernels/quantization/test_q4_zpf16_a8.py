# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU checks of the q4_zpf16_a8 kernels (fractional_q4) on every launch
path (dp4a GEMV, small-M tensor-core tiles with and without split-K, prefill
GEMM; plain and gate/up) at the tensor-parallel-2 shapes of Muse Glimmer 1.5.

* int8 activation quantization: bit-exact against Meta's reference.
* integer dots: with power-of-two scales every FP32 step is exact, so each
  output must equal the BF16 rounding of the exact result bit for bit.
* real scales and offsets: within FP32-accumulation noise plus one BF16
  rounding of the float64 exact result, and within the BF16 weight rounding
  of Meta's reference (dequantized BF16 weight, BF16 linear).

FRACTIONAL_Q4_CHECKPOINT selects real layer weights (synthetic otherwise).
"""

import json
import os
from pathlib import Path

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8 import dispatch
from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8.q4_zpf16_a8_quantized_gemm import (  # noqa: E501
    pack_q4_zpf16_linear,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="needs an sm80+ NVIDIA GPU",
)

GS = 256
CKPT = os.environ.get("FRACTIONAL_Q4_CHECKPOINT")

# (checkpoint names, rows kept, K shard index, K shards): TP=2 shapes per rank.
SHAPES = {
    "qkv": (["model.language_model.layers.4.self_attn.q_proj"], 2304, 0, 1),
    "o_proj": (["model.language_model.layers.7.self_attn.o_proj"], 6656, 1, 2),
    "down": (["model.language_model.layers.30.mlp.down_proj"], 6656, 0, 2),
    "gate_up": (
        [
            "model.language_model.layers.12.mlp.gate_proj",
            "model.language_model.layers.12.mlp.up_proj",
        ],
        9984,
        0,
        1,
    ),
}
K_FULL = {"qkv": 6656, "o_proj": 4096, "down": 19968, "gate_up": 6656}


def _load(names, rows, shard, shards, k_full):
    from safetensors import safe_open

    if not CKPT:
        g = torch.Generator().manual_seed(len(names) * 7 + rows)
        n = rows * len(names)
        k = k_full // shards
        return (
            torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8),
            (torch.rand(n, k // GS, generator=g) * 2e-3 + 1e-4).half(),
            (-7.5 + torch.randn(n, k // GS, generator=g) * 0.7).half(),
        )
    index = json.loads((Path(CKPT) / "model.safetensors.index.json").read_text())
    out = [[], [], []]
    for name in names:
        for i, suffix in enumerate(("weight_packed", "weight_scale", "weight_offset")):
            key = f"{name}.{suffix}"
            with safe_open(Path(CKPT) / index["weight_map"][key], "pt") as f:
                t = f.get_tensor(key)[:rows]
            cols = t.shape[1] // shards
            out[i].append(t[:, shard * cols : (shard + 1) * cols])
    return [torch.cat(t).contiguous() for t in out]


@pytest.fixture(scope="module", params=list(SHAPES))
def weight(request):
    names, rows, shard, shards = SHAPES[request.param]
    qdata, scale, offset = _load(names, rows, shard, shards, K_FULL[request.param])
    return request.param, qdata.cuda(), scale.cuda(), offset.cuda()


def ref_act_quant(x):
    x = x.float()
    scale = (x.abs().amax(-1, keepdim=True) * (1 / 127)).clamp_min(2**-24)
    scale = scale.half().float()
    return (x / scale).round().clamp(-127, 127), scale


def _activations(m, k, seed=0, small=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if small:
        # |codes| <= 10 except one 127 per row: every dot sum stays below 2^24.
        x = torch.randint(-10, 11, (m, k), generator=g, device="cuda").float()
        x[:, 0] = 127
        return x.bfloat16()
    x = torch.randn(m, k, generator=g, device="cuda") * 0.5
    x[:, :: max(1, k // 17)] *= 20
    x[1::3] += 0.3
    return x.bfloat16()


def _codes(qdata):
    n = qdata.shape[0]
    return torch.stack((qdata & 15, qdata >> 4), -1).reshape(n, -1)


def _exact(a, a_scale, qdata, scale, offset):
    """float64 a_scale * sum_g scale * (dot_g + offset * asum_g)."""
    n = qdata.shape[0]
    m, k = a.shape
    g = k // GS
    codes = _codes(qdata).double().reshape(n, g, GS)
    ab = a.double().reshape(m, g, GS)
    dot = torch.einsum("ngj,mgj->mng", codes, ab)
    asum = ab.sum(-1)
    y = (dot + offset.double()[None] * asum[:, None]) * scale.double()[None]
    return a_scale.double() * y.sum(-1)


def _silu_mul_bf16(y):
    gate, up = y.chunk(2, dim=-1)
    gate, up = gate.bfloat16(), up.bfloat16()
    return (torch.nn.functional.silu(gate).float() * up.float()).bfloat16()


def _configs(kind, m, n, k):
    """Every launch path legal for M, with a few splits."""
    gated = kind == "gate_up"
    out = []
    if m <= 4:
        for split in (1, 2, 4):
            out.append({"kernel": "gemv", "BN": 16, "BK": 1024, "warps": 4,
                        "stages": 1, "split_k": split})  # fmt: skip
    if m <= (32 if gated else 64):
        bm = 16 if m <= 16 else 32 if m <= 32 else 64
        for split in (1, 3, 4):
            if split <= k // GS:
                out.append({"kernel": "mma", "BLOCK_M": bm, "BLOCK_N": 64,
                            "warps": 4, "stages": 2, "split_k": split})  # fmt: skip
    for bm, bn, bk, w, st in ((64, 128, 128, 4, 3), (32, 128, 64, 4, 2)):
        out.append({"kernel": "prefill", "BLOCK_M": bm, "BLOCK_N": bn,
                    "BLOCK_K": bk, "warps": w, "stages": st})  # fmt: skip
    return out


MS = [1, 2, 3, 4, 7, 16, 24, 32, 48, 64, 100, 512, 2048]


@pytest.mark.parametrize("m", [1, 5, 64, 129, 4096])
@pytest.mark.parametrize("k", [2048, 6656, 9984])
def test_act_quant_exact(m, k):
    x = _activations(m, k, seed=m)
    x[0, :6] = torch.tensor([0.5, 1.5, -2.5, 127.0, -127.0, 63.5]).bfloat16()
    codes, scale, gsum = dispatch.act_quant(x, GS)
    q_ref, s_ref = ref_act_quant(x)
    assert torch.equal(scale.float(), s_ref[:, 0])
    assert torch.equal(codes.float(), q_ref)
    assert torch.equal(gsum, q_ref.reshape(m, -1, GS).sum(-1).int())
    # External amax (tensor-parallel full-row amax).
    amax = x.float().abs().amax(-1) * 2
    codes2, scale2, _ = dispatch.act_quant(x, GS, amax)
    s2 = (amax * (1 / 127)).clamp_min(2**-24).half()
    assert torch.equal(scale2, s2)
    assert torch.equal(
        codes2.float(), (x.float() / s2.float()[:, None]).round().clamp(-127, 127)
    )


@pytest.mark.parametrize("m", MS)
@pytest.mark.parametrize("offset_value", [0.0, -8.0, -7.5])
def test_integer_dots_bit_exact(weight, m, offset_value):
    kind, qdata, _, _ = weight
    n, k = qdata.shape[0], qdata.shape[1] * 2
    gated = kind == "gate_up"
    scale = torch.full((n, k // GS), 2.0**-12, dtype=torch.float16, device="cuda")
    offset = torch.full_like(scale, offset_value)
    packed = pack_q4_zpf16_linear(qdata)
    x = _activations(m, k, seed=m, small=True)
    a, a_scale, gsum = dispatch.act_quant(x, GS)
    y_exact = _exact(a, a_scale.float()[:, None], qdata, scale, offset)
    want = _silu_mul_bf16(y_exact.float()) if gated else y_exact.bfloat16()
    for config in _configs(kind, m, n, k):
        y = dispatch.run_quantized(
            gated, a, a_scale, gsum, packed, scale, offset, config
        )
        if gated:
            # silu runs in FP32 on the kernel side and in PyTorch here: compare
            # the exact gate/up bits through a tolerance of one BF16 ulp.
            torch.testing.assert_close(y.float(), want.float(), rtol=2**-7, atol=0,
                                       msg=str(config))  # fmt: skip
        else:
            assert torch.equal(y, want), (
                config,
                (y.float() - want.float()).abs().max(),
            )


@pytest.mark.parametrize("m", MS)
def test_real_scales_against_exact_and_reference(weight, m):
    kind, qdata, scale, offset = weight
    n, k = qdata.shape[0], qdata.shape[1] * 2
    gated = kind == "gate_up"
    packed = pack_q4_zpf16_linear(qdata)
    x = _activations(m, k, seed=100 + m)
    a, a_scale, gsum = dispatch.act_quant(x, GS)
    y_exact = _exact(a, a_scale.double()[:, None], qdata, scale, offset)
    codes = _codes(qdata).float().reshape(n, -1, GS)
    w = ((codes + offset.float()[..., None]) * scale.float()[..., None]).reshape(n, k)
    mag = a_scale.double()[:, None] * (a.abs().double() @ w.abs().double().T)
    y_ref = torch.nn.functional.linear((a.float() * a_scale.float()[:, None]).bfloat16(),
                                       w.bfloat16()).float()  # fmt: skip
    for config in _configs(kind, m, n, k):
        y = dispatch.run_quantized(
            gated, a, a_scale, gsum, packed, scale, offset, config
        )
        if gated:
            torch.testing.assert_close(y.float(), _silu_mul_bf16(y_exact.float()).float(),
                                       rtol=2**-6, atol=1e-3, msg=str(config))  # fmt: skip
            continue
        y = y.double()
        # One BF16 rounding plus FP32 accumulation noise on the summed magnitudes.
        err = (y - y_exact).abs()
        bound = 2**-8 * y_exact.abs() + 2**-20 * mag
        assert (err <= bound).all(), (config, (err / bound).max().item())
        # Meta's reference differs by its BF16 weight/activation roundings.
        err_ref = (y - y_ref.double()).abs()
        assert (err_ref <= 2**-7 * mag + 2**-7 * y_ref.double().abs()).all(), config


def test_default_dispatch_paths():
    """The table/heuristic picks a legal kernel for every M up to a prefill chunk."""
    qdata = torch.randint(0, 256, (512, 1024), dtype=torch.uint8, device="cuda")
    scale = torch.full((512, 8), 2.0**-10, dtype=torch.float16, device="cuda")
    offset = torch.full_like(scale, -7.5)
    packed = pack_q4_zpf16_linear(qdata)
    for gated in (False, True):
        for m in (1, 2, 3, 8, 33, 64, 65, 300, 8192):
            x = _activations(m, 2048, seed=m)
            y = dispatch.q4_zpf16_a8_linear(x, packed, scale, offset, gated=gated)
            a, a_scale, _ = dispatch.act_quant(x, GS)
            y_exact = _exact(a, a_scale.double()[:, None], qdata, scale, offset)
            want = _silu_mul_bf16(y_exact.float()) if gated else y_exact.bfloat16()
            torch.testing.assert_close(y.float(), want.float(), rtol=2**-6, atol=1e-2)


@pytest.mark.parametrize("m", [1, 7, 48, 300])
@pytest.mark.parametrize("k", [2048, 6656, 9984])
def test_fused_quant_matches_two_pass(m, k):
    from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8 import fused_quant

    x = _activations(m, k, seed=7 * m)
    x[0, :6] = torch.tensor([0.5, 1.5, -2.5, 127.0, -127.0, 63.5]).bfloat16()
    want = dispatch.act_quant(x, GS)
    got = fused_quant.quantize_rows(x, GS)
    for w, g in zip(want, got):
        assert torch.equal(w, g)
    amax = x.float().abs().amax(-1) * 1.5
    want = dispatch.act_quant(x, GS, amax)
    got = fused_quant.quantize_rows(x, GS, amax=amax)
    for w, g in zip(want, got):
        assert torch.equal(w, g)
    assert torch.equal(fused_quant.rows_amax(x), x.float().abs().amax(-1))


def _mostly_equal(got, want):
    """Codes from a fused producer: equal except where the producer's BF16
    output differs by an ulp from PyTorch's (reduction order)."""
    codes, scale, gsum = got
    codes_w, scale_w, _ = want
    same_scale = (scale == scale_w).float().mean().item()
    diff = (codes.int() - codes_w.int()).abs()
    rows = scale == scale_w
    assert same_scale > 0.97, same_scale
    assert diff[rows].max().item() <= 1
    assert (diff[rows] > 0).float().mean().item() < 1e-3
    assert torch.equal(gsum, codes.int().reshape(codes.shape[0], -1, GS).sum(-1))


@pytest.mark.parametrize("m", [1, 48, 300])
def test_fused_norm_quant(m):
    from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8 import fused_quant

    k, eps = 6656, 1e-5
    weight = (torch.randn(k, device="cuda") * 0.3).bfloat16()
    x = _activations(m, k, seed=m) * 3
    # GemmaRMSNorm.forward_native (vllm.ir.ops.rms_norm with weight + 1).
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    normed = (normed * (weight.float() + 1.0)).bfloat16()
    want = dispatch.act_quant(normed, GS)
    got = fused_quant.quantize_rows(x, GS, weight, eps)
    _mostly_equal(got, want)


@pytest.mark.parametrize("m", [1, 48, 300])
def test_fused_gate_quant(m):
    from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8 import fused_quant

    k = 2048
    a = _activations(m, k, seed=m)
    big = _activations(m, 2 * k + 256, seed=m + 1)
    gate = big[:, 256 : 256 + k]  # a strided view, like the qkvg split
    prod = torch.sigmoid(gate) * a
    want = dispatch.act_quant(prod, GS)
    got = fused_quant.quantize_rows(a, GS, gate=gate)
    _mostly_equal(got, want)
    torch.testing.assert_close(
        fused_quant.rows_amax(a, gate), prod.float().abs().amax(-1), rtol=2**-7, atol=0
    )
