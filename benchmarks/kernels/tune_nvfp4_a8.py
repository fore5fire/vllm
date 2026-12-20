# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune the NVFP4-weight / INT8-activation GEMM and compare it with Marlin
NVFP4 (W4A16) at the same shapes, over L2-cold weight copies in CUDA graphs.

  python tune_nvfp4_a8.py [--ms 1,48,8192] [--only gate_up:19968:6656]
      [--compile-only --worker i --workers W] [--baseline] --out table.json
"""

import argparse
import itertools
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from tune_q4_zpf16_a8 import Baseline, _graph_time_us  # noqa: E402

from vllm.model_executor.layers.quantization.utils.nvfp4_a8 import (  # noqa: E402
    default_config,
    nvfp4_a8_gemm,
)

SHAPES = [
    ("linear", 4352, 6656),  # q, k, v and output gate merged
    ("linear", 6656, 2048),  # o_proj
    ("gate_up", 19968, 6656),  # gate/up with SwiGLU
    ("linear", 6656, 9984),  # down_proj
    ("linear", 101024, 6656),  # lm_head
]
MS = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 128, 256, 512, 1024, 2048, 4096, 8192]


def candidates(m, k):
    out = []
    for bm, bn, w, st, split in itertools.product(
        (16, 32, 64, 128), (32, 64, 128), (4, 8), (2, 3, 4), (1, 2, 4, 8)
    ):
        if bm > max(16, 2 * m) or (m > 64 and bm < 32):
            continue
        if split > 1 and m > 256:
            continue
        if (k // 32) // split < st:
            continue
        out.append({"BLOCK_M": bm, "BLOCK_N": bn, "warps": w, "stages": st,
                    "split_k": split})  # fmt: skip
    return out


class Problem:
    def __init__(self, kind, n, k, max_m, l2_bytes=200 << 20):
        self.gated = kind == "gate_up"
        g = torch.Generator(device="cuda").manual_seed(0)
        copies = max(1, min(64, -(-l2_bytes // (n * k // 2 + n * k // 16))))
        self.weights = []
        for _ in range(copies):
            w = torch.randint(0, 256, (n, k // 2), generator=g, device="cuda",
                              dtype=torch.uint8)  # fmt: skip
            bs = (torch.rand(n, k // 16, generator=g, device="cuda") * 3 + 0.1)
            bs = bs.to(torch.float8_e4m3fn).view(torch.uint8)
            self.weights.append((w, bs, torch.full((n,), 1e-3, device="cuda")))
        self.a = torch.randint(-127, 128, (max_m, k), device="cuda", dtype=torch.int8)
        self.s = torch.full((max_m,), 1e-3, device="cuda", dtype=torch.float16)

    def run(self, m, config, copies=None):
        for w, bs, rs in self.weights[:copies]:
            nvfp4_a8_gemm(self.a[:m], self.s[:m], w, bs, rs, self.gated, config)

    def time_us(self, m, config):
        return _graph_time_us(lambda: self.run(m, config), len(self.weights))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--ms", default="")
    ap.add_argument("--out", default="nvfp4_a8_table.json")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--baseline", action="store_true")
    args = ap.parse_args()
    shapes = SHAPES
    if args.only:
        keep = set(args.only.split(","))
        shapes = [s for s in shapes if f"{s[0]}:{s[1]}:{s[2]}" in keep]
    ms = [int(m) for m in args.ms.split(",")] if args.ms else MS
    table = {"device": torch.cuda.get_device_name(), "entries": {}, "timings": {}}
    index = 0
    for kind, n, k in shapes:
        key = f"{kind}:{n}:{k}"
        prob = Problem(kind, n, k, max(ms))
        base = None
        if args.baseline and not args.compile_only:
            base = Baseline(kind, n, k, max(ms))
        rows, timings = [], {}
        for m in ms:
            results = []
            for config in candidates(m, k):
                index += 1
                if args.compile_only:
                    if index % args.workers == args.worker:
                        try:
                            prob.run(m, config, copies=1)
                        except Exception as e:  # noqa: BLE001
                            print("compile failed", key, m, config, repr(e)[:200])
                    continue
                try:
                    results.append((prob.time_us(m, config), config))
                except Exception as e:  # noqa: BLE001
                    print("skip", key, m, config, repr(e)[:160], flush=True)
            if args.compile_only:
                continue
            results.sort(key=lambda r: r[0])
            best_t, best = results[0]
            rows.append([m, best])
            t = {"nvfp4_a8": round(best_t, 2),
                 "default": round(prob.time_us(m, default_config(m, n, k)), 2)}  # fmt: skip
            if base is not None:
                t["marlin_nvfp4"] = round(base.marlin_us(m), 2)
                t["bf16_cublas"] = round(base.bf16_us(m), 2)
            timings[m] = t
            print(f"{key} M={m}: {t} best {best}", flush=True)
        if not args.compile_only:
            rows[-1][0] = 1 << 30
            table["entries"][key] = rows
            table["timings"][key] = timings
            with open(args.out, "w") as f:
                json.dump(table, f, indent=1)
        del prob, base
        torch.accelerator.empty_cache()


if __name__ == "__main__":
    main()
