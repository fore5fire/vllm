# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4-weight / INT8-activation GEMM against the float64 exact product.

Runs on a GPU, or on CPU under TRITON_INTERPRET=1. NVFP4_CHECKPOINT selects
real layer weights (random codes and scales otherwise)."""

import json
import os
from pathlib import Path

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.nvfp4_a8 import (
    nvfp4_a8_gemm,
    reference,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = os.environ.get("NVFP4_CHECKPOINT")
# Triton's CPU interpreter truncates FP32 -> BF16 instead of rounding to nearest.
BF16_ULP = 2**-7 if os.environ.get("TRITON_INTERPRET") == "1" else 2**-8


def _weight(name, rows, k):
    if CKPT:
        from safetensors import safe_open

        index = json.loads((Path(CKPT) / "model.safetensors.index.json").read_text())
        out = []
        for suffix in ("weight", "weight_scale", "weight_scale_2"):
            key = f"{name}.{suffix}"
            with safe_open(Path(CKPT) / index["weight_map"][key], "pt") as f:
                t = f.get_tensor(key)
            out.append(t[:rows, : k // (2 if suffix == "weight" else 16)]
                       if t.dim() == 2 else t)  # fmt: skip
        w, bs, gs = out
        return (w.contiguous(), bs.contiguous().view(torch.uint8),
                gs.float().reshape(1).expand(rows).contiguous())  # fmt: skip
    g = torch.Generator().manual_seed(rows + k)
    w = torch.randint(0, 256, (rows, k // 2), generator=g, dtype=torch.uint8)
    bs = (torch.rand(rows, k // 16, generator=g) * 3 + 0.02).to(torch.float8_e4m3fn)
    gs = torch.full((rows,), 1e-3)
    return w, bs.view(torch.uint8), gs


def _acts(m, k):
    g = torch.Generator().manual_seed(m * 31 + k)
    a = torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8)
    s = (torch.rand(m, generator=g) * 1e-2 + 1e-4).half()
    return a, s


CASES = [
    ("model.language_model.layers.5.mlp.down_proj", 96, 1024),
    ("model.language_model.layers.5.self_attn.q_proj", 128, 3328 * 2),
    ("model.language_model.layers.5.mlp.gate_proj", 64, 512),
]


@pytest.mark.parametrize("name,rows,k", CASES)
@pytest.mark.parametrize("m", [1, 5, 33, 70])
@pytest.mark.parametrize("split", [1, 2])
def test_matches_exact(name, rows, k, m, split):
    w, bs, gs = (t.to(DEV) for t in _weight(name, rows, k))
    a, s = (t.to(DEV) for t in _acts(m, k))
    want = reference(a, s, w, bs, gs)
    for bm, bn in ((16, 64), (32, 32)):
        cfg = {"BLOCK_M": bm, "BLOCK_N": bn, "warps": 4, "stages": 2, "split_k": split}
        y = nvfp4_a8_gemm(a, s, w, bs, gs, config=cfg).double()
        # One BF16 rounding of the exact result, plus FP32 accumulation noise.
        mag = reference(a.abs(), s, w & 0x77, bs, gs).abs()  # magnitudes (approx)
        err = (y - want).abs()
        assert (err <= BF16_ULP * want.abs() + 2**-18 * mag + 1e-30).all(), (
            cfg, err.max().item())


@pytest.mark.parametrize("m", [1, 33])
@pytest.mark.parametrize("split", [1, 2])
def test_gated(m, split):
    k, f = 512, 64
    w, bs, gs = (t.to(DEV) for t in _weight("model.language_model.layers.5.mlp.gate_proj", 2 * f, k))
    a, s = (t.to(DEV) for t in _acts(m, k))
    want = reference(a, s, w, bs, gs, gated=True)
    cfg = {"BLOCK_M": 16, "BLOCK_N": 32, "warps": 4, "stages": 2, "split_k": split}
    y = nvfp4_a8_gemm(a, s, w, bs, gs, gated=True, config=cfg).double()
    torch.testing.assert_close(y, want, rtol=4 * BF16_ULP, atol=1e-6)


def test_e2m1_and_e4m3_tables():
    # Every E2M1 code and every finite E4M3 scale, through the kernel: one
    # 16-block per (code, scale) pair via a one-hot activation.
    codes = torch.arange(16, dtype=torch.uint8)
    w = (codes | (codes << 4)).repeat(8)[None].repeat(16, 1)  # [16, 128]: K=256
    finite = torch.tensor([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=torch.uint8)
    bs = finite.repeat(2)[: 16 * 16].reshape(16, 16)
    gs = torch.ones(16)
    a = torch.zeros(256, 256, dtype=torch.int8)
    a[torch.arange(256), torch.arange(256)] = 1
    s = torch.ones(256, dtype=torch.float16)
    args = [t.to(DEV) for t in (a, s, w.contiguous(), bs.contiguous(), gs)]
    y = nvfp4_a8_gemm(*args).double()
    want = reference(*args)
    if BF16_ULP == 2**-8:
        assert torch.equal(y, want.bfloat16().double())
    else:
        assert ((y - want).abs() <= BF16_ULP * want.abs()).all()
