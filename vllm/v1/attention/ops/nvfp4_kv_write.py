# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE.executorch file in vllm/model_executor/layers/quantization/utils/q4_zpf16_a8/.
#
# The E2M1 and software E4M3 rounding helpers are ported from ExecuTorch
# 3c0b0e2a backends/cuda/triton/kernels/nvfp4_kv.py and nvfp4_quantized_gemm.py
# (``_e2m1_code``, ``_e4m3_encode_nonneg``); the paged-cache write around them
# is vLLM's.
"""NVFP4 KV cache write with the quantizer Meta trained Muse Glimmer with.

Per block of 16 head_dim elements, global scale 1 (ExecuTorch ``nvfp4_kv``):

    s    = e4m3_rn(clamp(amax(|block|) * fl32(1 / 6), 0, 448))
    code = e2m1_rn(x * fl32(1 / s))     (IEEE-rounded reciprocal; +0 if s == 0)

Codes saturate at +-6 and keep the sign of tiny negatives (-0, code 8). The
FlashInfer append kernel divides ``amax / 6.0`` instead, which differs from
the multiply by the rounded reciprocal in the last bit and so, rarely, in the
E4M3 rounding; this kernel reproduces the trained quantizer exactly. It
writes FlashInfer's NVFP4 page views: K and V codes [pages, H, N, D/2] and
scales [pages, H, N, D/16] in any stride order (HND or NHD pages).
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_SIXTH = tl.constexpr(torch.tensor(1 / 6, dtype=torch.float32).item())


@triton.jit
def _e2m1_code(v):
    """fp32 -> E2M1 code, round to nearest even, saturating, sign from the sign
    bit (so tiny negatives give -0 like ``cvt.rn.satfinite``)."""
    a = tl.abs(v)
    c = tl.where(a > 0.25, 1, 0)
    c = tl.where(a >= 0.75, 2, c)
    c = tl.where(a > 1.25, 3, c)
    c = tl.where(a >= 1.75, 4, c)
    c = tl.where(a > 2.5, 5, c)
    c = tl.where(a >= 3.5, 6, c)
    c = tl.where(a > 5.0, 7, c)
    sign = (v.to(tl.uint32, bitcast=True) >> 28) & 8
    return c.to(tl.uint32) | sign


@triton.jit
def _e4m3_encode_nonneg(x):
    """Non-negative FP32 -> E4M3 byte as ``cvt.rn.satfinite``: round to nearest
    even (subnormals included), saturating at 448, NaN -> 0x7F. Software below
    SM89, bit-exact with the native conversion."""
    u = x.to(tl.uint32, bitcast=True)
    normal = ((u + 0x7FFFF + ((u >> 20) & 1)) >> 20).to(tl.int32) - (120 << 3)
    sub = libdevice.rint(x * 512.0).to(tl.int32)
    code = tl.minimum(tl.where(x < 0.015625, sub, normal), 0x7E)
    return tl.where(x == x, code, 0x7F).to(tl.uint8)


@triton.jit
def _e4m3_to_f32(b):
    u = b.to(tl.int32)
    e = (u >> 3) & 15
    normal = (((u & 0x7F) << 20) + (120 << 23)).to(tl.float32, bitcast=True)
    return tl.where(e == 0, (u & 7).to(tl.float32) * 0.001953125, normal)


@triton.jit
def _nvfp4_kv_write_kernel(
    KEY,
    VALUE,
    SLOTS,
    KD,
    KS,
    VD,
    VS,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    sd_p,
    sd_h,
    sd_n,
    ss_p,
    ss_h,
    ss_n,
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    side = tl.program_id(2)
    slot = tl.load(SLOTS + token).to(tl.int64)
    if slot < 0:
        return
    page = slot // BLOCK_SIZE
    entry = slot % BLOCK_SIZE
    d = tl.arange(0, D)
    if side == 0:
        x = tl.load(KEY + token * stride_kt + head * stride_kh + d).to(tl.float32)
        data, scales = KD, KS
    else:
        x = tl.load(VALUE + token * stride_vt + head * stride_vh + d).to(tl.float32)
        data, scales = VD, VS
    blocks = tl.reshape(x, (D // 16, 16))
    amax = tl.max(tl.abs(blocks), 1)
    raw = tl.minimum(tl.maximum(amax * _SIXTH, 0.0), 448.0)
    s_byte = _e4m3_encode_nonneg(raw)
    s = _e4m3_to_f32(s_byte)
    inv = tl.where(s != 0, tl.div_rn(1.0, tl.where(s != 0, s, 1.0)), 0.0)
    scaled = tl.where((s != 0)[:, None], blocks * inv[:, None], 0.0)
    codes = tl.reshape(_e2m1_code(scaled), (D // 2, 2))
    lo, hi = tl.split(codes)
    packed = (lo | (hi << 4)).to(tl.uint8)
    base = page * sd_p + head * sd_h + entry * sd_n
    tl.store(data + base + tl.arange(0, D // 2), packed)
    sbase = page * ss_p + head * ss_h + entry * ss_n
    tl.store(scales + sbase + tl.arange(0, D // 16), s_byte)


def nvfp4_kv_write(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    data: tuple[torch.Tensor, torch.Tensor],
    scales: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Quantize ``key``/``value`` [T, H, D] (BF16 or FP16) into the NVFP4 cache
    views ``data`` (K, V codes [pages, H, N, D/2] as uint8) and ``scales``
    (K, V E4M3 [pages, H, N, D/16]) given in head-major index order, at the
    flat slots ``slot_mapping`` [>=T'] (negative slots are skipped; only the
    first ``slot_mapping.shape[0]`` rows are written)."""
    kd, vd = data
    ks, vs = (s.view(torch.uint8) for s in scales)
    t = slot_mapping.shape[0]
    h, d = key.shape[1], key.shape[2]
    if t == 0:
        return
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert kd.stride() == vd.stride() and ks.stride() == vs.stride()
    assert kd.stride(-1) == 1 and ks.stride(-1) == 1
    _nvfp4_kv_write_kernel[(t, h, 2)](
        key, value, slot_mapping, kd, ks, vd, vs,
        key.stride(0), key.stride(1), value.stride(0), value.stride(1),
        kd.stride(0), kd.stride(1), kd.stride(2),
        ks.stride(0), ks.stride(1), ks.stride(2),
        BLOCK_SIZE=kd.shape[2], D=d, num_warps=1,
    )  # fmt: skip


def nvfp4_kv_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch twin of the kernel on [..., D]: (codes uint8 [..., D/2], scale
    bytes uint8 [..., D/16]), following ExecuTorch's
    ``nvfp4_block_scale_reference`` (gs = 1) and E2M1 rounding."""
    xf = x.float().reshape(*x.shape[:-1], -1, 16)
    sixth = torch.tensor(1 / 6, dtype=torch.float32, device=x.device)
    amax = xf.abs().amax(-1)
    s = (amax * sixth).clamp(0, 448).to(torch.float8_e4m3fn)
    sf = s.float()
    one = torch.ones((), dtype=torch.float32, device=x.device)
    inv = torch.where(sf != 0, one / torch.where(sf != 0, sf, one), 0.0)
    v = torch.where((sf != 0)[..., None], xf * inv[..., None], 0.0)
    a = v.abs()
    c = (a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int()
    c += (a > 2.5).int() + (a >= 3.5).int() + (a > 5.0).int()
    c = c | (torch.signbit(v).int() << 3)
    c = c.reshape(*x.shape[:-1], -1, 2)
    codes = (c[..., 0] | (c[..., 1] << 4)).to(torch.uint8)
    return codes, s.view(torch.uint8)


def nvfp4_kv_fake_quant(x: torch.Tensor) -> torch.Tensor:
    """``x`` [..., D] quantized as the cache stores it and decoded back to its
    dtype (exact: E2M1 x E4M3 values fit BF16), for comparing attention over a
    BF16 cache holding the same values."""
    codes, scales = nvfp4_kv_reference(x)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device)
    nib = torch.stack((codes & 15, codes >> 4), -1).reshape(*x.shape[:-1], -1).long()
    val = lut[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
    s = scales.view(torch.float8_e4m3fn).float()
    out = val.reshape(*x.shape[:-1], -1, 16) * s[..., None]
    return out.reshape(x.shape).to(x.dtype)
