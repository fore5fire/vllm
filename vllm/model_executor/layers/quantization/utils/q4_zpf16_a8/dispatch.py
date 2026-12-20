# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launches the q4_zpf16_a8 kernels ported from ExecuTorch for one concrete M.

Every call quantizes the BF16 activation per token to INT8 (Meta's
``int8_act_quant``), then runs one of three integer GEMMs on the q4_zpf16
weight, picked per (N, K, M) from a tuned table:

  gemv     dp4a, up to 4 rows per CTA (decode of a few sequences)
  mma      INT8 tensor-core tiles of up to 64 rows (batched decode)
  prefill  INT8 tensor-core GEMM with the 3xTF32 offset term (large M)

Configs are fixed per entry instead of autotuned at run time: vLLM captures
CUDA graphs over many batch sizes, and Triton's autotuner would time configs
inside the capture. ``Q4_ZPF16_A8_CONFIG`` names a JSON table written by
``benchmarks/kernels/tune_q4_zpf16_a8.py``; without one, the table shipped for
the device (``configs/``) is used, else the heuristic below.
"""

import functools
import json
import os
from pathlib import Path

import torch
import triton

from ._utils import SPLIT_K_CANDIDATES, _splitk_reduce_kernel
from .int8_act_quant import _int8_act_quant_kernel
from .q4_zpf16_a8_gated_gemm import (
    _q4_zpf16_a8_gate_up_gemv,
    _q4_zpf16_a8_gate_up_kernel,
    _q4_zpf16_a8_gate_up_prefill_kernel,
    _reduce_gate_up,
)
from .q4_zpf16_a8_gemv import MAX_ROWS_PER_CTA, _q4_zpf16_a8_gemv, _reduce_splits
from .q4_zpf16_a8_prefill_gemm import _q4_zpf16_a8_gemm_prefill_kernel
from .q4_zpf16_a8_quantized_gemm import Q4_ZPF16_K_BLOCK
from .q4_zpf16_a8_small_m_gemm import SMALL_M_BUCKETS, _q4_zpf16_a8_kernel

# Largest M of the tensor-core small-M kernel (its row-block grid is sized by
# the bucket, so rows beyond it go to the prefill GEMM).
MMA_MAX_M = SMALL_M_BUCKETS[-1]

GEMV_MAX_M = 2
MMA_DEFAULT_TILES = ((16, 16, 128, 8, 3), (32, 32, 64, 4, 3), (64, 64, 128, 4, 2))
PREFILL_DEFAULT = {
    "BLOCK_M": 64,
    "BLOCK_N": 128,
    "BLOCK_K": 128,
    "warps": 4,
    "stages": 3,
}


def act_quant(
    x: torch.Tensor,
    group_size: int,
    amax: torch.Tensor | None = None,
    block_k: int | None = None,
    num_warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BF16 [M, K] -> (codes int8 [M, K], scale fp16 [M], group sums int32
    [M, K / group_size]). ``amax`` (fp32 [M]) replaces the row's own amax."""
    m, k = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    codes = torch.empty((m, k), device=x.device, dtype=torch.int8)
    scale = torch.empty((m,), device=x.device, dtype=torch.float16)
    group_sum = torch.empty((m, k // group_size), device=x.device, dtype=torch.int32)
    if m == 0:
        return codes, scale, group_sum
    if block_k is None or num_warps is None:
        block_k, num_warps = act_quant_launch(m, k)
    bk = max(group_size, min(block_k, triton.next_power_of_2(k)))
    chunks = triton.cdiv(k, bk)
    # Splitting long rows across programs cuts latency while M is small; past
    # 128 rows the row re-reads cost more than they save.
    parts = chunks if m <= 128 else 1
    _int8_act_quant_kernel[(m, parts)](
        x,
        codes,
        scale,
        group_sum,
        amax if amax is not None else scale,
        x.stride(0),
        bk * (1 if parts > 1 else chunks),
        k,
        group_size,
        bk,
        amax is not None,
        num_warps=num_warps,
    )
    return codes, scale, group_sum


def act_quant_launch(m: int, k: int) -> tuple[int, int]:
    """(BK, num_warps) of the activation quantizer."""
    return 4096, 16


def _bucket(m: int) -> int:
    return next(b for b in SMALL_M_BUCKETS if m <= b)


def _sms(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _fill_split(ctas: int, k: int, device) -> int:
    """Smallest split-K whose grid covers the SMs (Meta's dynamic-M rule)."""
    legal = [c for c in SPLIT_K_CANDIDATES if c <= k // Q4_ZPF16_K_BLOCK]
    sms = _sms(device)
    return next((c for c in legal if ctas * c >= sms), legal[-1])


def default_config(kind: str, m: int, n: int, k: int, device) -> dict:
    gated = kind == "gate_up"
    if m <= GEMV_MAX_M:
        bn = 16
        rows = min(MAX_ROWS_PER_CTA, triton.next_power_of_2(m))
        ctas = triton.cdiv(n // 2 if gated else n, bn // 2 if gated else bn)
        ctas *= triton.cdiv(m, rows)
        return {
            "kernel": "gemv",
            "BN": bn,
            "BK": 1024,
            "warps": 4,
            "stages": 1,
            "split_k": _fill_split(ctas, k, device),
        }
    if m <= (32 if gated else MMA_MAX_M):
        _, bm, bn, warps, stages = next(t for t in MMA_DEFAULT_TILES if m <= t[0])
        ctas = triton.cdiv(n, bn) * triton.cdiv(_bucket(m), bm)
        return {
            "kernel": "mma",
            "BLOCK_M": bm,
            "BLOCK_N": bn,
            "warps": warps,
            "stages": stages,
            "split_k": _fill_split(ctas, k, device),
        }
    return {"kernel": "prefill", **PREFILL_DEFAULT}


class ConfigTable:
    """Per (kind, N, K): ascending [max_m, config] entries; an M takes the
    first entry with max_m >= M."""

    def __init__(self, table: dict):
        self.entries = {}
        for key, rows in table.get("entries", {}).items():
            kind, n, k = key.split(":")
            self.entries[(kind, int(n), int(k))] = sorted(
                ((int(r[0]), r[1]) for r in rows), key=lambda r: r[0]
            )

    def lookup(self, kind: str, m: int, n: int, k: int, device) -> dict:
        rows = self.entries.get((kind, n, k))
        if rows:
            for max_m, config in rows:
                if m <= max_m:
                    return config
        return default_config(kind, m, n, k, device)


def _device_table_path(device) -> Path:
    name = torch.cuda.get_device_name(device).replace(" ", "_")
    return Path(__file__).parent / "configs" / f"{name}.json"


@functools.cache
def config_table(device_index: int) -> ConfigTable:
    path = os.environ.get("Q4_ZPF16_A8_CONFIG")
    p = Path(path) if path else _device_table_path(device_index)
    if p.is_file():
        return ConfigTable(json.loads(p.read_text()))
    return ConfigTable({})


def _launch_gemv(gated, a, a_scale, gsum, qdata, scale, offset, c, out):
    m, k = a.shape
    n = qdata.shape[0]
    split = c["split_k"]
    rows = min(MAX_ROWS_PER_CTA, triton.next_power_of_2(m))
    gs = k // scale.shape[1]
    partial = (
        torch.empty((split, m, n), device=a.device, dtype=torch.float32)
        if split > 1
        else out
    )
    meta = dict(BN=c["BN"], BK=c["BK"], num_warps=c["warps"], num_stages=c["stages"])
    if gated:
        grid = (triton.cdiv(n // 2, c["BN"] // 2), triton.cdiv(m, rows), split)
        _q4_zpf16_a8_gate_up_gemv[grid](
            a, a_scale, gsum, qdata, scale, offset, partial, m, n, k, split, rows,
            gs, False, **meta,
        )  # fmt: skip
        if split > 1:
            _reduce_gate_up[(triton.cdiv(m * (n // 2), 1024),)](
                partial, a_scale, out, m, partial.stride(0), n, split, True, False,
                1024,
            )  # fmt: skip
    else:
        grid = (triton.cdiv(n, c["BN"]), triton.cdiv(m, rows), split)
        _q4_zpf16_a8_gemv[grid](
            a, a_scale, gsum, qdata, scale, offset, partial, m, n, k, split, rows,
            gs, **meta,
        )  # fmt: skip
        if split > 1:
            _reduce_splits[(triton.cdiv(m * n, 1024),)](
                partial, a_scale, out, m, n, split, 1024, num_warps=4
            )


def _launch_mma(gated, a, a_scale, gsum, qdata, scale, offset, c, out):
    m, k = a.shape
    n = qdata.shape[0]
    split = c["split_k"]
    bucket = _bucket(m)
    gs = k // scale.shape[1]
    if split > 1:
        # Sized by the bucket so the strides (constexprs) do not vary with M.
        partial = torch.empty((split, bucket, n), device=a.device, dtype=torch.float32)
        strides = partial.stride()
    else:
        partial = out
        strides = (0, *out.stride())
    grid = (triton.cdiv(n, c["BLOCK_N"]), triton.cdiv(bucket, c["BLOCK_M"]), split)
    meta = dict(
        BLOCK_M=c["BLOCK_M"],
        BLOCK_N=c["BLOCK_N"],
        SPLIT_K=split,
        PIPELINE_STAGES=c["stages"],
        num_warps=c["warps"],
        num_stages=c["stages"],
    )
    kernel = _q4_zpf16_a8_gate_up_kernel if gated else _q4_zpf16_a8_kernel
    extra = {"SWIGLU_FP32": False} if gated else {}
    kernel[grid](
        a, a_scale, gsum, qdata, scale, offset, partial, m, n, k, *strides, 0,
        bucket, gs, **meta, **extra,
    )  # fmt: skip
    if split > 1:
        if gated:
            _reduce_gate_up[(triton.cdiv(m * (n // 2), 1024),)](
                partial, a_scale, out, m, partial.stride(0), n, split, False, False,
                1024,
            )  # fmt: skip
        else:
            block_m = min(bucket, 32)
            _splitk_reduce_kernel[(triton.cdiv(n, 64), triton.cdiv(m, block_m))](
                partial, out, m, n, *partial.stride(), *out.stride(), BLOCK_M=block_m,
                BLOCK_N=64, SPLIT_K=split, num_warps=4, num_stages=1,
            )  # fmt: skip


def _launch_prefill(gated, a, a_scale, gsum, qdata, scale, offset, c, out):
    m, k = a.shape
    n = qdata.shape[0]
    gs = k // scale.shape[1]
    bm, bn = c["BLOCK_M"], c["BLOCK_N"]
    meta = dict(
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=min(c["BLOCK_K"], gs),
        PIPELINE_STAGES=c["stages"],
        num_warps=c["warps"],
        num_stages=c["stages"],
    )
    if gated:
        grid = (triton.cdiv(m, bm) * triton.cdiv(n // 2, bn // 2),)
        _q4_zpf16_a8_gate_up_prefill_kernel[grid](
            a, a_scale, gsum, qdata, scale, offset, out, m, n, k, gs, **meta,
            SWIGLU_FP32=False,
        )  # fmt: skip
    else:
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _q4_zpf16_a8_gemm_prefill_kernel[grid](
            a, a_scale, gsum, qdata, scale, offset, out, m, n, k, gs, **meta
        )


_LAUNCH = {"gemv": _launch_gemv, "mma": _launch_mma, "prefill": _launch_prefill}


def run_quantized(
    gated: bool,
    a: torch.Tensor,
    a_scale: torch.Tensor,
    gsum: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    config: dict | None = None,
) -> torch.Tensor:
    """The GEMM on already-quantized activations; BF16 [M, N] (or [M, N/2]
    of silu(gate) * up when ``gated``)."""
    m, k = a.shape
    n = qdata.shape[0]
    out = torch.empty(
        (m, n // 2 if gated else n), device=a.device, dtype=torch.bfloat16
    )
    if m == 0:
        return out
    if config is None:
        kind = "gate_up" if gated else "linear"
        config = config_table(a.device.index).lookup(kind, m, n, k, a.device)
    if config["kernel"] == "mma" and m > MMA_MAX_M:
        config = {"kernel": "prefill", **PREFILL_DEFAULT}
    _LAUNCH[config["kernel"]](
        gated, a, a_scale, gsum, qdata, scale, offset, config, out
    )
    return out


def warmup(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    gated: bool,
    max_m: int = 8192,
) -> None:
    """Compile every kernel variant a weight of this shape can launch.

    Triton specializes integer arguments on divisibility by 16, so a launch
    with a new M class (an odd prefill chunk, for instance) compiles on the
    request path and stalls it for seconds. Runs each config of the table at
    its largest M, below that M, and at the smallest M it serves."""
    n, half_k = qdata.shape
    k = half_k * 2
    gs = k // scale.shape[1]
    kind = "gate_up" if gated else "linear"
    table = config_table(qdata.device.index)
    rows = table.entries.get((kind, n, k)) or []
    bounds = sorted(
        {1, 2, 3, 16, 17, 64, 65, max_m - 1, max_m}
        | {b for r in rows for b in (min(r[0], max_m), min(r[0], max_m) - 1)}
    )
    a = torch.zeros((max_m, k), device=qdata.device, dtype=torch.int8)
    a_scale = torch.ones((max_m,), device=qdata.device, dtype=torch.float16)
    gsum = torch.zeros((max_m, k // gs), device=qdata.device, dtype=torch.int32)
    for m in bounds:
        if m >= 1:
            run_quantized(gated, a[:m], a_scale[:m], gsum[:m], qdata, scale, offset)


def reference_gemm(
    codes: torch.Tensor,
    a_scale: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    gated: bool = False,
    rows_per_chunk: int = 8192,
    fp32: bool = False,
) -> torch.Tensor:
    """With ``fp32``, the same product without any BF16 rounding of the
    weight or activation (FP32 GEMM, no TF32): the exact math the integer
    kernels compute, up to FP32 accumulation. Otherwise Meta's eager reference (torchao_8da4w_reference.py) on the kernel
    layout: the activation dequantized and rounded to BF16, the weight
    dequantized to BF16, a BF16 linear; ``gated`` then applies
    ``F.silu(gate) * up`` in BF16."""
    n, half_k = qdata.shape
    k = half_k * 2
    gs = k // scale.shape[1]
    xq = codes.float() * a_scale.float()[:, None]
    if not fp32:
        xq = xq.bfloat16()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    outs = []
    for i in range(0, n, rows_per_chunk):
        p = qdata[i : i + rows_per_chunk]
        r = p.shape[0]
        blocks = p.reshape(r, -1, 128)
        codes_w = torch.cat((blocks & 15, blocks >> 4), -1).reshape(r, -1, gs).float()
        w = (codes_w + offset[i : i + r].float()[..., None]) * scale[i : i + r].float()[
            ..., None
        ]
        w = w.reshape(r, k)
        outs.append(torch.nn.functional.linear(xq, w if fp32 else w.bfloat16()))
    torch.backends.cuda.matmul.allow_tf32 = tf32
    y = torch.cat(outs, dim=-1).bfloat16()
    if gated:
        gate, up = y.chunk(2, dim=-1)
        y = torch.nn.functional.silu(gate) * up
    return y


def dequant_linear_a16(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    gated: bool = False,
    rows_per_chunk: int = 8192,
) -> torch.Tensor:
    """W4A16: BF16 ``x`` times the weight dequantized to BF16 (Meta's A16
    serving mode), for comparing against the INT8-activation recipe."""
    n, half_k = qdata.shape
    k = half_k * 2
    gs = k // scale.shape[1]
    outs = []
    for i in range(0, n, rows_per_chunk):
        p = qdata[i : i + rows_per_chunk]
        r = p.shape[0]
        blocks = p.reshape(r, -1, 128)
        codes_w = torch.cat((blocks & 15, blocks >> 4), -1).reshape(r, -1, gs).float()
        w = (codes_w + offset[i : i + r].float()[..., None]) * scale[i : i + r].float()[
            ..., None
        ]
        outs.append(torch.nn.functional.linear(x, w.reshape(r, k).bfloat16()))
    y = torch.cat(outs, dim=-1)
    if gated:
        gate, up = y.chunk(2, dim=-1)
        y = torch.nn.functional.silu(gate) * up
    return y


def q4_zpf16_a8_linear(
    x: torch.Tensor,
    qdata: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    amax: torch.Tensor | None = None,
    gated: bool = False,
) -> torch.Tensor:
    """BF16 ``x`` [M, K] times the packed q4_zpf16 weight [N, K] with per-token
    INT8 activations; ``gated`` returns silu(gate) * up for rows [gate; up]."""
    from .fused_quant import MAX_ROW, quantize_rows

    group_size = x.shape[1] // scale.shape[1]
    if x.shape[1] <= MAX_ROW:
        a, a_scale, gsum = quantize_rows(x, group_size, amax=amax)
    else:
        a, a_scale, gsum = act_quant(x, group_size, amax)
    return run_quantized(gated, a, a_scale, gsum, qdata, scale, offset)
