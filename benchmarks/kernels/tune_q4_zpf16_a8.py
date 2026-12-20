# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune the q4_zpf16_a8 (fractional_q4) kernel configs for this GPU.

For every (kind, N, K) shape and M it times each legal launch (dp4a GEMV,
small-M tensor-core tiles x split-K, prefill GEMM tiles) in a CUDA graph over
enough weight copies to keep the weights out of L2, as in a real forward
pass, and writes the fastest per M to a JSON table that
``q4_zpf16_a8/dispatch.py`` reads (``Q4_ZPF16_A8_CONFIG`` or
``configs/<device>.json``).

Triton compiles every variant on first launch; ``--compile-only --worker i
--workers W`` runs the launches of every W-th candidate so W processes fill
the Triton cache in parallel before the timing pass.

  python tune_q4_zpf16_a8.py --shapes glimmer-tp2 --out table.json
"""

import argparse
import itertools
import json
import time

import torch

from vllm.model_executor.layers.quantization.utils.q4_zpf16_a8 import dispatch

GS = 256

# Muse Glimmer 1.5 per-rank shapes at TP=2: (kind, N, K).
SHAPES = {
    "glimmer-tp2": [
        ("linear", 4352, 6656),  # qkvg_proj (q, k, v and output gate merged)
        ("linear", 2304, 6656),  # qkv_proj
        ("linear", 2048, 6656),  # output_gate_proj
        ("linear", 6656, 2048),  # o_proj
        ("gate_up", 19968, 6656),  # gate_up_proj (fused SwiGLU)
        ("linear", 6656, 9984),  # down_proj
        ("linear", 101024, 6656),  # lm_head
    ],
}
DECODE_MS = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
PREFILL_MS = [128, 256, 512, 1024, 2048, 4096, 8192]


def candidates(kind, m, n, k):
    out = []
    blocks = k // GS
    if m <= 8:
        for bn, bk, w, st, split in itertools.product(
            (8, 16, 32), (512, 1024), (2, 4, 8), (1, 2), (1, 2, 4, 8)
        ):
            if split <= blocks and (bk // GS) <= blocks:
                out.append({"kernel": "gemv", "BN": bn, "BK": bk, "warps": w,
                            "stages": st, "split_k": split})  # fmt: skip
    if m <= 64:
        bucket = dispatch._bucket(m)
        for bm, bn, w, st, split in itertools.product(
            (16, 32, 64), (64, 128), (4, 8), (2, 3, 4), (1, 2, 4, 8)
        ):
            if bm > max(16, bucket) or split > blocks:
                continue
            out.append({"kernel": "mma", "BLOCK_M": bm, "BLOCK_N": bn, "warps": w,
                        "stages": st, "split_k": split})  # fmt: skip
    if m >= 16:
        for bm, bn, bk, w, st in (
            (64, 128, 128, 4, 3),
            (64, 128, 128, 4, 2),
            (64, 128, 64, 4, 3),
            (32, 128, 128, 4, 3),
            (64, 256, 128, 8, 3),
            (64, 128, 128, 8, 4),
            (128, 128, 128, 8, 3),
            (128, 128, 64, 8, 3),
            (128, 64, 128, 4, 3),
            (128, 256, 64, 8, 3),
            (64, 64, 128, 4, 4),
        ):
            if bm > 32 and m < 64:
                continue
            out.append({"kernel": "prefill", "BLOCK_M": bm, "BLOCK_N": bn,
                        "BLOCK_K": bk, "warps": w, "stages": st})  # fmt: skip
    return out


class Problem:
    def __init__(self, kind, n, k, max_m, l2_bytes=200 << 20):
        self.gated = kind == "gate_up"
        g = torch.Generator(device="cuda").manual_seed(0)
        weight_bytes = n * k // 2 + 2 * n * (k // GS) * 2
        copies = max(1, min(64, -(-l2_bytes // weight_bytes)))
        self.weights = [
            (
                torch.randint(
                    0, 256, (n, k // 2), generator=g, device="cuda", dtype=torch.uint8
                ),  # fmt: skip
                (torch.rand(n, k // GS, generator=g, device="cuda") * 1e-3).half(),
                (-7.5 + torch.randn(n, k // GS, generator=g, device="cuda")).half(),
            )
            for _ in range(copies)
        ]
        x = torch.randn(max_m, k, generator=g, device="cuda").bfloat16()
        self.act = dispatch.act_quant(x, GS)

    def run(self, m, config, copies=None):
        a, s, gs = (t[:m] for t in self.act)
        for qdata, scale, offset in self.weights[:copies]:
            dispatch.run_quantized(self.gated, a, s, gs, qdata, scale, offset, config)

    def time_us(self, m, config, replays=5):
        self.run(m, config)  # compile + warm
        torch.accelerator.synchronize()
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            self.run(m, config)
            torch.accelerator.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                self.run(m, config)
        torch.accelerator.synchronize()
        times = []
        for _ in range(replays):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / len(self.weights))
        del graph
        times.sort()
        return times[len(times) // 2]


def _graph_time_us(fn, per_call, replays=5):
    fn()
    torch.accelerator.synchronize()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        fn()
        torch.accelerator.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            fn()
    torch.accelerator.synchronize()
    times = []
    for _ in range(replays):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / per_call)
    times.sort()
    return times[len(times) // 2]


class Baseline:
    """The same shape as NVFP4 weights through vLLM's Marlin W4A16 kernel (the
    current Muse Glimmer path on sm80) and as BF16 weights through cuBLAS,
    with SiluAndMul after gate/up, over L2-cold weight copies."""

    def __init__(self, kind, n, k, max_m, l2_bytes=200 << 20):
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
            prepare_fp4_layer_for_marlin,
        )

        self.gated = kind == "gate_up"
        self.n, self.k = n, k
        g = torch.Generator(device="cuda").manual_seed(1)
        copies = max(1, min(64, -(-l2_bytes // (n * k // 2))))
        self.layers = []
        for _ in range(copies):
            layer = torch.nn.Module()
            layer.output_size_per_partition = n
            layer.input_size_per_partition = k
            layer.params_dtype = torch.bfloat16
            w = torch.randint(0, 256, (n, k // 2), generator=g, device="cuda",
                              dtype=torch.uint8)  # fmt: skip
            sc = torch.rand(n, k // 16, generator=g, device="cuda") * 4 + 0.5
            layer.weight = torch.nn.Parameter(w, requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(
                sc.to(torch.float8_e4m3fn), requires_grad=False
            )
            layer.weight_global_scale = torch.nn.Parameter(
                torch.tensor(1e-3, device="cuda"), requires_grad=False
            )
            prepare_fp4_layer_for_marlin(layer)
            self.layers.append(layer)
        bcopies = max(1, min(64, -(-l2_bytes // (n * k * 2))))
        self.bf16 = [
            torch.randn(n, k, generator=g, device="cuda").bfloat16() * 0.01
            for _ in range(bcopies)
        ]
        self.x = torch.randn(max_m, k, generator=g, device="cuda").bfloat16()

    def _act(self, y):
        if not self.gated:
            return y
        out = torch.empty(y.shape[0], y.shape[1] // 2, dtype=y.dtype, device=y.device)
        torch.ops._C.silu_and_mul(out, y)
        return out

    def marlin_us(self, m):
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
            apply_fp4_marlin_linear,
        )

        x = self.x[:m]

        def fn():
            for layer in self.layers:
                self._act(apply_fp4_marlin_linear(
                    x, layer.weight, layer.weight_scale, layer.weight_global_scale,
                    None, self.n, self.k))  # fmt: skip

        return _graph_time_us(fn, len(self.layers))

    def bf16_us(self, m):
        x = self.x[:m]

        def fn():
            for w in self.bf16:
                self._act(torch.nn.functional.linear(x, w))

        return _graph_time_us(fn, len(self.bf16))


def act_quant_us(m, k):
    x = torch.randn(m, k, device="cuda").bfloat16()
    return _graph_time_us(lambda: dispatch.act_quant(x, GS), 1, replays=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="glimmer-tp2")
    ap.add_argument("--only", default="", help="comma list of kind:N:K to tune")
    ap.add_argument("--ms", default="")
    ap.add_argument("--out", default="q4_zpf16_a8_table.json")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--baseline",
        action="store_true",
        help="also time Marlin NVFP4 (W4A16) and BF16 cuBLAS",
    )
    args = ap.parse_args()

    shapes = SHAPES[args.shapes]
    if args.only:
        keep = set(args.only.split(","))
        shapes = [s for s in shapes if f"{s[0]}:{s[1]}:{s[2]}" in keep]
    ms = [int(m) for m in args.ms.split(",")] if args.ms else DECODE_MS + PREFILL_MS
    table = {"device": torch.cuda.get_device_name(), "entries": {}, "timings": {}}
    index = 0
    for kind, n, k in shapes:
        key = f"{kind}:{n}:{k}"
        prob = Problem(kind, n, k, max(ms))
        base = (
            Baseline(kind, n, k, max(ms))
            if args.baseline and not args.compile_only
            else None
        )
        rows, timings = [], {}
        for m in ms:
            results = []
            for config in candidates(kind, m, n, k):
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
                except Exception as e:  # noqa: BLE001  (e.g. out of shared memory)
                    print("skip", key, m, config, repr(e)[:160], flush=True)
            if args.compile_only:
                continue
            results.sort(key=lambda r: r[0])
            best_t, best = results[0]
            rows.append([m, best])
            by_kernel = {}
            for t, c in results:
                by_kernel.setdefault(c["kernel"], (t, c))
            timings[m] = {kname: round(t, 2) for kname, (t, _) in by_kernel.items()}
            dflt = dispatch.default_config(kind, m, n, k, "cuda")
            dflt_t = prob.time_us(m, dflt)
            timings[m]["default"] = round(dflt_t, 2)
            if base is not None:
                aq = act_quant_us(m, k)
                timings[m]["act_quant"] = round(aq, 2)
                timings[m]["int8_total"] = round(aq + best_t, 2)
                timings[m]["marlin_nvfp4"] = round(base.marlin_us(m), 2)
                timings[m]["bf16_cublas"] = round(base.bf16_us(m), 2)
            print(f"{key} M={m}: best {best_t:.1f} us {best} | per kernel "
                  f"{timings[m]}", flush=True)  # fmt: skip
        if not args.compile_only:
            rows[-1][0] = 1 << 30
            table["entries"][key] = rows
            table["timings"][key] = timings
            with open(args.out, "w") as f:
                json.dump(table, f, indent=1)
        del prob, base
        torch.accelerator.empty_cache()
    print("done", time.strftime("%T"))


if __name__ == "__main__":
    main()
