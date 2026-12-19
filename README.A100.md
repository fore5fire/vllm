# Mistral 5 Nano (NemoChonk) on NVIDIA A100 / GA100 (`sm_80`)

Upstream `mistral/Mistral5-NemoChonk-Preview` targets Hopper (`sm_90`) and Blackwell (`sm_100`) only. This fork ports and optimizes Mistral 5 Nano (95B-A7B MXFP4/MXFP8, 3-token MTP, 1M context, vision) to run at full **1,048,576-token context** on a **single 80 GiB NVIDIA A100 / GA100 (`sm_80`)** — with **FP8 KV cache**, **~162–165 tok/s single-stream decode** (`12.65 ms/step`, reasoning up to `209 tok/s`), **~9,000–10,300 tok/s prefill**, and **5/5 needle recall at 1M tokens**.

---

## Quick Start (30-second Docker build)

No C++/CUDA compilation is required — [`Dockerfile.a100`](Dockerfile.a100) layers this fork's Python sources and `sm_80` Triton kernels onto the stock `vllm/vllm-openai` nightly image for base commit `5443de9`.

```bash
git clone https://github.com/duggasco/Mistral5-NemoChonk-A100.git
cd Mistral5-NemoChonk-A100

# 1. Build (~30s once base image is pulled)
docker build -f Dockerfile.a100 -t mistral5-vllm-a100:sm80-r6 .

# 2. Serve from a local checkpoint directory (or set MODEL_ID for HuggingFace Hub)
MODEL_SRC=/path/to/NemoChonk-Nano-95B-A7B ./scripts/serve-a100.sh serve

# Check readiness & logs
./scripts/serve-a100.sh logs
./scripts/serve-a100.sh status
```

Or run `docker run` directly:

```bash
docker run -d --name mistral5-a100 --gpus '"device=0"' --ipc host \
  -p 8000:8000 \
  -v /path/to/model:/model:ro \
  -e VLLM_MTP_DRAFT_HEAD=int4 \
  mistral5-vllm-a100:sm80-r6 /model \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --tensor-parallel-size 1 \
  --max-model-len 1048576 --max-num-seqs 8 \
  --gpu-memory-utilization 0.97 \
  --kv-cache-dtype fp8_ds_mla --max-num-batched-tokens 8192 \
  --compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,64,128,256,384,512,768,1024,1408]}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice
```

> **Note on reasoning & sampling:** Mistral 5 takes `reasoning_effort` in `{"low", "high", "max"}` (no thinking-off mode; default `low`). Recommended sampling is `temperature: 1.0`, `top_p: 1.0`, `min_p: 0.005`.

---

## Measured Performance (1× NVIDIA A100 80GB PCIe, `sm_80`)

Measured on `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` (`fp8_ds_mla` KV cache, `BATCHED=8192`, `DRAFT_HEAD=int4`, `SPEC_K=3`, `PREFILL_CG=[1..1408]`, single stream, real Python stdlib source text):

### Prefill (`pp`) & Decode Step Time Across Context Depths

| Prompt Depth | Prefill (`tok/s`) | Cold Read Time | Decode Step (`ms/step`) | Decode (`tok/s`) |
|---:|---:|---:|---:|---:|
| `300` | **3,883–4,282** | `0.07–0.08 s` | `12.74 ms` | `164.3` |
| `594` | **5,758** | `0.10 s` | `12.80 ms` | `164.3` |
| `994` | **6,768** | `0.15 s` | `12.85 ms` | `146.8` |
| `1,481` | **8,097** | `0.18 s` | `12.81 ms` | `151.7` |
| `2,185` | **9,067** | `0.24 s` | `13.08 ms` | `166.2` |
| `6,858` | **10,318** | `0.66 s` | `13.14 ms` | `157.4` |
| `32,251` | **9,673** | `3.33 s` | `13.56 ms` | `157.0` |
| `133,805` | **9,021** | `14.83 s` | `14.09 ms` | `153.0` |
| `275,341` | **8,232** | `33.45 s` | `14.33 ms` | `170.6` |
| `684,513` | **6,586** | `103.94 s` | `17.23 ms` | — |
| `1,000,105` *(5-needle, incl. answer)* | **5,245** | `190.7 s` (`5/5`) | — | — |

### Fixed 5-Prompt Decode Workload (`tg_ab`, 500 tokens each, `temperature=0`)

| Prompt | Tokens/Step | Step Time | Throughput |
|---|---:|---:|---:|
| `code` | `2.16` | `12.70 ms` | **`170.5 tok/s`** |
| `prose` | `1.94` | `12.61 ms` | **`154.3 tok/s`** |
| `reasoning` | `2.65` | `12.70 ms` | **`209.5 tok/s`** |
| `structured` | `2.00` | `12.69 ms` | **`158.2 tok/s`** |
| `french-german` | `1.69` | `12.57 ms` | **`134.9 tok/s`** |
| **Overall** | **`2.04`** | **`12.65 ms`** | **`162.0 tok/s`** |

### Accuracy & Long-Context Validation

- **1M-token needle recall (5 planted facts per depth)**:
  - `250,000` tokens: **5/5** in `30.8 s` (`8,107 tok/s` incl. answer)
  - `600,000` tokens: **5/5** in `90.3 s` (`6,643 tok/s` incl. answer)
  - `1,000,000` tokens: **5/5** in `190.7 s` (`5,245 tok/s` incl. answer)
- **KV cache pool**: `1,561` blocks (**~2.14M tokens**, 2.04 full 1M windows) at `--gpu-memory-utilization 0.97` (`78.6 / 81.9 GiB` peak during 1M read).
- **GPQA Diamond** (verified on FP8 K/V `sm_80` kernels): **181 / 198** at `reasoning_effort=high` (vs `174 / 198` on BF16 K/V).
- **Functional gate**: alias, high-effort reasoning, code, tool calling, vision, 100K needle, long reasoning (`\boxed{12}`), speculative decode acceptance — **7/7 PASS**.

---

## What's Inside the `sm_80` Port (17 Files)

All changes live in Python/Triton — zero custom C++ extensions to compile:

| Component | Files | What it does |
|---|---|---|
| **Capability & MXFP4/MXFP8 dispatch** | `mxfp4_routed_experts.py`, `deep_gemm.py`, `sparse_attn_indexer.py` | Unlocks `sm_80` capability check; routes MXFP4 routed experts through Humming `sm_80` kernels and MXFP8 trunk linear layers through Marlin. |
| **Fused FP16-TC DSA Indexer Scoring** | `vllm/utils/mqa_logits_torch.py` *(new)* | Replaces SM90+ DeepGEMM `fp8_fp4_mqa_logits` with fused `sm_80` Triton FP16 tensor-core kernels (prefill 12× faster vs torch fallback; paged decode reads each KV page once across request rows, 10× faster at 1M, CUDA-graph safe). |
| **Bit-exact Software FP8 (`e4m3fn`) KV Cache & Fused Indexer** | `sparse_mqa_fp8_cache.py`, `sparse_mqa_triton.py`, `sparse_mqa.py`, `indexer.py` | Triton lacks `tl.float8e4nv` below `sm_89`. Integer-arithmetic IEEE-754 bit-conversion gives **0 / 260,096 byte diffs** against `sm_89+` hardware `e4m3fn` across every finite BF16 value, enabling `fp8_ds_mla` (2.14M-token KV pool) and fusing indexer `k_norm` + FP8 quant + cache write. |
| **Fused Linear-Attention (GDP) Decode & Prefill Checkpointing** | `gdp.py` | Adds fused `sm_80` Triton Gated DeltaProduct decode kernel (unlocking `gdn_decode_prep` and FULL CUDA graphs) and enables FLA align-mode prefill checkpointing on a 64-token grid (eliminates 2-step `1408 + tail` prefill splits up to 8,192 tokens; bit-exact `0.00e+00` vs split prefill). |
| **Small-Batch BF16 GEMV** | `layers/utils.py`, `router/gate_linear.py` | Fused `sm_80` Triton BF16 GEMV for small-batch (`M <= 4..8`) router and latent projections where cuBLAS runs well below A100 HBM bandwidth (`-1.0 ms/step`). |
| **MoE Bookkeeping Fusion** | `moe_align_block_size.py`, `moe_fused_mul_sum.py`, `fused_humming_moe.py`, `moe.py` | Single-CTA Triton block alignment for small decode batches (`<= 160` routes, falling back to C++ above) and fuses `routed_expert_norm` into `moe_fused_mul_sum` across all 29 MoE layers (`-0.2 ms/step`). |
| **4-Bit Marlin MTP Drafter Head** | `mtp.py` | Quantizes the drafter's copy of the 262K LM head to `uint4b8` (`g=32`, 6-point per-group MSE scale search) or `uint4` asym via `sm_80` Marlin (`-0.68 ms/step`, `-0.35 GiB` VRAM, target output unchanged). |
| **Exact `3×1024` Decode Micro-Kernels** | `wide_residual.py`, `indexer.py` | Unmasked `3×1024` Triton `wide_residual` (`0` ULP diff vs 4096-padded original) and `3×1024` Triton `LayerNorm(3072)` for indexer `q_input_norm` (`2.37×` faster than PyTorch). |

---

## Tuning Knobs

| Env Var / Flag | Default | Options & Tradeoffs |
|---|---|---|
| `VLLM_MTP_DRAFT_HEAD` | `int4` | `int4` / `int4_g32` (`uint4b8` MSE g32, 0.42 GiB, fastest exact-target), `int4_g64`, `int4_g128`, `int4_asym`, `int4_asym_g64`, `mxfp8` (0.77 GiB), `bf16` (0 GiB extra, ~2.87 ms/step). |
| `VLLM_MTP_DRAFT_SHORTLIST` | unset (full 262K) | Optional prefix row count (multiple of 64 in `[1024, 262144]`, e.g. `131072`) for greedy MTP drafting; automatically ignored if probabilistic drafting, watermarking, or adaptive verification is active. |
| `KV_DTYPE` (`--kv-cache-dtype`) | `fp8_ds_mla` | `fp8_ds_mla` (~2.14M KV pool, recommended) or `bfloat16` (exact 16-bit K/V, ~1.23M KV pool). |
| `BATCHED` (`--max-num-batched-tokens`) | `8192` | Matches whole hybrid KV blocks (`5 × 1408 = 7,040` FP8 or `10 × 768 = 7,680` BF16). Lowering to `2048` trades ~18–22% long-context pp for ~12% more KV pool. |
| `PREFILL_CG` | `[1..1408]` | Sparse piecewise prefill CUDA graph sizes; set `PREFILL_CG=""` to reclaim ~0.34 GiB VRAM if short-prompt TTFT is not important. |
| `--kernel-config.sparse_indexer_topk_backend` | `auto` (`persistent`) | Set to `flashinfer` if workloads stay predominantly >262K context (`-0.67 ms/step` at 600K, `-1.10 ms/step` at 1M; costs `+0.04–0.22 ms` at 32K–131K). |

---

## Running the `sm_80` Unit Tests

Stop any running container using the GPU first, then run the standalone correctness & parity suites inside the built image:

```bash
for t in test_mqa_logits_triton.py test_fp8_sm80_ops.py test_moe_bookkeeping.py test_gdp_ckpt.py test_draft_head.py test_decode_micro.py; do
  docker run --rm --gpus all \
    -v "$PWD/tests/sm80:/tests:ro" \
    --entrypoint python3 mistral5-vllm-a100:sm80-r6 "/tests/$t"
done
```

## License

Apache 2.0 (same as upstream `vllm` and `mistral/Mistral5-NemoChonk-Preview`).
