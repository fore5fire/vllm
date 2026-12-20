# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NVFP4 KV write against the trained quantizer's torch twin, bit for bit,
on HND and NHD page views, and against FlashInfer's append for reference."""

import pytest
import torch

from vllm.v1.attention.ops.nvfp4_kv_write import nvfp4_kv_reference, nvfp4_kv_write

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

H, D, BS = 2, 128, 16


def _inputs(t, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn(t, H, D, generator=g, device="cuda")
    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True))  # post-QK-norm K
    v = torch.randn(t, H, D, generator=g, device="cuda") * 3
    v[0, 0, :16] = 0  # zero block
    v[0, 1, :16] = 1e-6  # scale rounds to 0
    v[1, 0, :16] = 5000.0  # saturates
    v[1, 1, :16] = -1e-6
    # amax * fl32(1/6) at E4M3 rounding ties: 6 * (1.0625) = 6.375 etc.
    for i, m in enumerate((6.375, 6.125, 0.09375 * 6, 3.0 * 1.0625)):
        v[2, i % H, 16 * (i + 1) : 16 * (i + 2)] = torch.linspace(-m, m, 16)
    return k.bfloat16(), v.bfloat16()


def _pages(num_pages, layout):
    shape = (num_pages, H, BS) if layout == "HND" else (num_pages, BS, H)
    out = []
    for width in (D // 2, D // 2, D // 16, D // 16):
        t = torch.full((*shape, width), 0xAB, dtype=torch.uint8, device="cuda")
        out.append(t if layout == "HND" else t.transpose(1, 2))
    return out


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("t", [1, 5, 300])
def test_bitwise_against_reference(layout, t):
    k, v = _inputs(max(t, 3))[0][:t], _inputs(max(t, 3))[1][:t]
    num_pages = (t + BS - 1) // BS + 2
    slots = torch.randperm(num_pages * BS, device="cuda")[:t]
    skipped = slots[0].item()
    if t > 1:
        slots[0] = -1
    kd, vd, ks, vs = _pages(num_pages, layout)
    nvfp4_kv_write(k, v, slots, (kd, vd), (ks, vs))
    kc, kscale = nvfp4_kv_reference(k)
    vc, vscale = nvfp4_kv_reference(v)
    for i in range(t):
        s = slots[i].item()
        p, e = divmod(s, BS) if s >= 0 else (None, None)
        if p is None:
            continue
        assert torch.equal(kd[p, :, e], kc[i]) and torch.equal(ks[p, :, e], kscale[i])
        assert torch.equal(vd[p, :, e], vc[i]) and torch.equal(vs[p, :, e], vscale[i])
    if t > 1:  # the skipped slot is untouched
        p, e = divmod(skipped, BS)
        assert (kd[p, :, e] == 0xAB).all() and (vs[p, :, e] == 0xAB).all()


def test_reference_decodes_within_half_step():
    k, v = _inputs(64, seed=3)
    codes, scales = nvfp4_kv_reference(v)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    nib = torch.stack((codes & 15, codes >> 4), -1).reshape(*v.shape[:-1], -1).long()
    val = lut[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
    s = scales.view(torch.float8_e4m3fn).float()
    deq = (val.reshape(*v.shape[:-1], -1, 16) * s[..., None]).reshape(v.shape)
    vb = v.float().reshape(*v.shape[:-1], -1, 16)
    err = (deq.reshape_as(vb) - vb.clamp(-6 * s[..., None], 6 * s[..., None])).abs()
    assert (err <= s[..., None] * 1.0 + 1e-6).all()  # at most half the widest step


def test_mismatch_rate_vs_flashinfer():
    from flashinfer import nvfp4_quantize_append_paged_kv_cache_with_slot_mapping

    k, v = _inputs(4096, seed=7)
    num_pages = 4096 // BS
    slots = torch.arange(4096, device="cuda")
    ours = _pages(num_pages, "HND")
    fi = _pages(num_pages, "HND")
    nvfp4_kv_write(k, v, slots, (ours[0], ours[1]), (ours[2], ours[3]))
    nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
        k, v, slots, (fi[0], fi[1]), (fi[2].view(torch.float8_e4m3fn),
        fi[3].view(torch.float8_e4m3fn)), 1.0, 1.0, kv_layout="HND")  # fmt: skip
    diff = [(a != b).float().mean().item() for a, b in zip(ours, fi)]
    print("flashinfer mismatch fraction (k codes, v codes, k scales, v scales):", diff)
    assert max(diff) < 1e-2


def test_twin_matches_executorch_reference():
    """The torch twin against ExecuTorch's own `nvfp4_kv_quantize_reference`, the
    quantizer Muse Glimmer's KV cache is trained with. Set EXECUTORCH_NVFP4_KV to
    the path of ExecuTorch's backends/cuda/triton/kernels/nvfp4_kv.py."""
    import importlib.util
    import os

    path = os.environ.get("EXECUTORCH_NVFP4_KV")
    if not path or not os.path.exists(path):
        pytest.skip("EXECUTORCH_NVFP4_KV not set")
    spec = importlib.util.spec_from_file_location("et_nvfp4_kv", path)
    et = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(et)
    k, v = _inputs(4096, seed=3)
    rows = torch.cat([k, v, _inputs(3)[1]]).flatten(0, 1)
    tiny = torch.randn(64, D, device="cuda") * 1e-3  # block amax under the 2^-9 scale floor
    rows = torch.cat([rows, tiny.bfloat16()])
    codes, scales = nvfp4_kv_reference(rows)
    et_codes, et_scales = et.nvfp4_kv_quantize_reference(rows)
    assert torch.equal(codes, et_codes)
    assert torch.equal(scales.view(torch.uint8), et_scales)
