<p align="center">
  <a href="https://mistral.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/mistral-logo-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="assets/mistral-logo-light.svg">
      <img src="assets/mistral-logo-light.svg" alt="Mistral" height="72">
    </picture>
  </a>
</p>

<h1 align="center">Mistral 5 — NemoChonk Preview on vLLM</h1>

<p align="center">
  <strong>Native vLLM serving engine for Mistral 5 Nano (95B-A7B) and Mistral 5 Flash (422B-A24B)</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Models-Nano%2095B--A7B%20%7C%20Flash%20422B--A24B-FF8205?style=flat-square" alt="Models">
  <img src="https://img.shields.io/badge/Context-1M%20Tokens-FA500F?style=flat-square" alt="1M Context">
  <img src="https://img.shields.io/badge/GPUs-A100%20%2F%20GA100%20(sm__80)%20%7C%20Hopper%20%7C%20Blackwell-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="A100, Hopper, and Blackwell">
  <img src="https://img.shields.io/badge/Weights-MXFP4%20MoE%20%2B%20MTP-FFAF00?style=flat-square" alt="MXFP4 and MTP">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="Apache 2.0"></a>
</p>

> **NVIDIA A100 / GA100 (`sm_80`) Fork:** Full single-card **80 GiB A100 / GA100 (`sm_80`)** port of Mistral 5 Nano (95B-A7B MXFP4) with bit-exact software FP8 (`fp8_ds_mla`) KV cache (~2.14M-token pool), fused FP16-TC indexer scoring, fused GDP decode + FLA prefill checkpointing, 4-bit Marlin MTP drafter head, and sparse prefill CUDA graphs (**181/198 GPQA Diamond**, **5/5 needle recall at 1M tokens**).
>
> **See [`README.A100.md`](README.A100.md)** for the 30-second [`Dockerfile.a100`](Dockerfile.a100) build, [`scripts/serve-a100.sh`](scripts/serve-a100.sh) launcher, tuning knobs, and [`tests/sm80/`](tests/sm80/) test suite.

### A100 80GB (`sm_80`) Measured Speed (`pp` & `tg`, single stream, FP8 KV cache, MTP `K=3`)

| Context Depth | Prefill (`pp`) | Cold Read Time | Decode (`tg`) | Step Time |
|---:|---:|---:|---:|---:|
| `300` tok | **3,883–4,282 tok/s** | `0.07–0.08 s` | **164.3 tok/s** | `12.74 ms` |
| `1,481` tok | **8,097 tok/s** | `0.18 s` | **151.7 tok/s** | `12.81 ms` |
| `2,185` tok | **9,067 tok/s** | `0.24 s` | **166.2 tok/s** | `13.08 ms` |
| `6,858` tok | **10,318 tok/s** | `0.66 s` | **157.4 tok/s** | `13.14 ms` |
| `32,251` tok | **9,673 tok/s** | `3.33 s` | **157.0 tok/s** | `13.56 ms` |
| `133,805` tok | **9,021 tok/s** | `14.83 s` | **153.0 tok/s** | `14.09 ms` |
| `275,341` tok | **8,232 tok/s** | `33.45 s` | **170.6 tok/s** | `14.33 ms` |
| `684,513` tok | **6,586 tok/s** | `103.94 s` | — | `17.23 ms` |
| `1,000,105` tok (5-needle) | **5,245 tok/s** *(incl. answer)* | `190.7 s` (`5/5`) | — | — |

Fixed 5-prompt decode benchmark (`500` tok each, `temperature=0`, `reasoning_effort=low`): **`162.0 tok/s` overall (`12.65 ms/step`, `2.04 tok/step`)** — `code` `170.5`, `prose` `154.3`, `reasoning` **`209.5`**, `structured` `158.2`, `french-german` `134.9 tok/s`.

---

<br>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="assets/mistral-5-nano.gif" alt="Mistral 5 Nano" width="140"><br><br>
      <strong>Mistral 5 Nano</strong><br>
      <sub>95B total · 7B active · 1M context · Multimodal</sub><br>
      <sub>~58 GiB MXFP4 · Runs on <strong>1× GPU</strong></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/mistral-5-flash.gif" alt="Mistral 5 Flash" width="140"><br><br>
      <strong>Mistral 5 Flash</strong><br>
      <sub>422B total · 24B active · 1M context · Multimodal</sub><br>
      <sub>~241 GiB MXFP4 · Runs on <strong>2–4× Blackwell</strong> / <strong>4× H200</strong> / <strong>8× H100</strong></sub>
    </td>
  </tr>
</table>

<br>

This repository is a [vLLM](https://github.com/vllm-project/vllm) fork maintained by **Mistral** with the model implementations, quantization kernels, and sparse attention kernels required to serve **Mistral 5 Nano** and **Mistral 5 Flash** through an OpenAI-compatible API.

> [!WARNING]
> **Disclaimer: this is not max brrrr.** This repository is a *reference implementation*.

### Highlights

- **Hybrid GDP + Sparse MQA architecture:** combines linear-attention throughput with sparse full-attention recall up to **1M tokens** (`1,048,576`).
- **MXFP4 Mixture-of-Experts:** 512 routed experts (10 active + 1 shared) running on FlashInfer CuTe-DSL W4A8 kernels on **Blackwell** and Humming kernels on **Hopper**.
- **Built-in 3-token MTP:** multi-token prediction speculative decoding drafter shipped directly inside the checkpoints.
- **Native multimodal, reasoning & tools:** Pixtral vision encoder (native resolution up to 1540 px), configurable `reasoning_effort` (`low`, `high`, `max`), and native function calling.
- **Zero-config quantization:** quantization schemes are auto-detected from the checkpoint metadata — no manual `--quantization` flag required.

---

## Contents

- [Requirements](#requirements)
- [Weights](#weights)
- [Install](#install)
- [Serve the models](#serve-the-models)
- [Query the server](#query-the-server)
- [Reference results](#reference-results)
- [Known limitations](#known-limitations)
- [License](#license)

---

## Requirements

### Hardware

Both **NVIDIA Blackwell** (`SM100` / `SM103`) and **NVIDIA Hopper** (`SM90`) GPUs are supported.

| Model | Params (Total / Active) | Checkpoint Size | Blackwell (`B200` / `GB200` / `B300` / `GB300`) | Hopper (`H100` / `H200`) |
| --- | --- | --- | --- | --- |
| **Mistral 5 Nano** | 95B / 7B | ~58 GiB | **1× GPU** (`TP=1`) | **1× H100 / H200** (`TP=1`) |
| **Mistral 5 Flash** | 422B / 24B | ~241 GiB | **2× minimum**, **4× recommended** (`TP=4`) | **4× H200** (`TP=4`) or **8× H100** (`TP=8`) |

- **Blackwell (recommended):** unlocks FlashInfer CuTe-DSL W4A8 MoE kernels, compiled FlashMLA SM100 sparse-MQA kernels, and cuDNN Frost GDP prefill for maximum throughput.
- **Hopper:** runs MXFP4 routed experts through Humming kernels, sparse-MQA through Triton kernels, and GDP through FLA.

### Software

- **Python:** `>= 3.11, < 3.15`
- **CUDA:** 13.x toolchain (`nvcc 13.2` tested; CUDA `>= 12.8` required for SM100 FlashMLA)
- **Core stack:** PyTorch `2.14.0`, FlashInfer `0.7.6.post1`, `mistral-common >= 2.0.0rc1` (`tekken.json` v15)
- **Source-build prerequisites (for `--no-build-isolation`):** `git` plus `requirements/build/cuda.txt` (`cmake >= 3.26.1`, `ninja`, `setuptools >= 78.1.1,<81.0.0`, `setuptools-rust >= 1.9.0`, `torch`, ...)

---

## Weights

If you're here, you've probably already found the BitTorrent magnets — nicely done (and remember to seed!).

Once downloaded, each checkpoint directory should contain Mistral's sharded consolidated format:

```text
mistral-5-nano-mxfp4/                           # ~58 GiB (7 files)
├── consolidated-00001-of-00004.safetensors
├── ...
├── consolidated-00004-of-00004.safetensors
├── consolidated.safetensors.index.json
├── params.json
└── tekken.json

mistral-5-flash-mxfp4/                          # ~241 GiB (16 files)
├── consolidated-00001-of-00013.safetensors
├── ...
├── consolidated-00013-of-00013.safetensors
├── consolidated.safetensors.index.json
├── params.json
└── tekken.json
```

---

## Install

### Blackwell (build from source — recommended)

This repository pins FlashMLA (`cmake/external_projects/flashmla.cmake`) to a commit with optimized **SM100 sparse-MQA** attention kernels that are only included in a source build.

```bash
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git
cd Mistral5-NemoChonk-Preview

# Build tools (cmake, ninja, setuptools<81, setuptools-rust, torch, ...).
# --no-build-isolation below builds against this environment, so install them first.
pip install -r requirements/build/cuda.txt

# Compile for Blackwell only (B200/GB200 = 10.0, B300/GB300 = 10.3): much faster
# than the default list of architectures.
export TORCH_CUDA_ARCH_LIST="10.0;10.3"

# Full CUDA build, with the Run:ai model streamer extra for fast multi-GPU loading.
pip install -e '.[runai]' --no-build-isolation
```

- `uv pip install` works for both steps too, as long as the second one remains a source build.
- Set `MAX_JOBS` (e.g. `MAX_JOBS=8`) if parallel CUDA compilation runs low on host RAM. A Rust toolchain is optional.
- Omit `[runai]` (`pip install -e . --no-build-isolation`) if you only serve Mistral 5 Nano on 1 GPU.

Check the server startup logs to confirm the compiled SM100 attention kernels are active:

- **Optimized (source build):** `SPARSE_MQA runs vLLM's FlashMLA kernels on SM100.`
- **Fallback (precompiled wheel):** `This vLLM build's FlashMLA has no sparse-MQA kernels; SPARSE_MQA runs its Triton kernels on SM100.`

### Hopper (or quick start with precompiled binaries)

On **Hopper (H100 / H200)**, sparse-MQA uses Triton kernels rather than SM100 FlashMLA, so you can skip the CUDA compilation step with `VLLM_USE_PRECOMPILED=1` (this also works on Blackwell if you want a fast setup using Triton sparse-MQA):

```bash
git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git
cd Mistral5-NemoChonk-Preview
pip install 'setuptools>=78.1.1,<81.0.0' 'setuptools-rust>=1.9.0,<1.14'
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \
  pip install -e '.[runai]' --no-build-isolation
```

*(Pinning `VLLM_PRECOMPILED_WHEEL_COMMIT` matches the upstream vLLM base commit directly without fetching upstream git history or drifting to a newer nightly ABI. If you need a full source build on Hopper, install `requirements/build/cuda.txt` and build with `TORCH_CUDA_ARCH_LIST="9.0"`.)*

---

## Serve the models

Both checkpoints auto-detect their quantization scheme from `params.json` and safetensors headers — no `--quantization` flag is needed.

### Mistral 5 Nano (1× GPU)

```bash
vllm serve ./mistral-5-nano-mxfp4 \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  --enable-auto-tool-choice \
  --max-model-len 1048576
```

### Mistral 5 Flash (4× Blackwell or 4× H200)

Adjust `--tensor-parallel-size` to your setup (`2` on 2× B200/B300, `4` on 4× B200/GB200/B300/GB300/H200, or `8` on 8× H100):

```bash
vllm serve ./mistral-5-flash-mxfp4 \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format runai_streamer \
  --model-loader-extra-config '{"distributed": true}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  --enable-auto-tool-choice \
  --tensor-parallel-size 4 \
  --max-model-len 1048576
```

> [!TIP]
> `--load-format runai_streamer` with `'{"distributed": true}'` speeds up multi-GPU checkpoint loading. If you did not install the `[runai]` extra, replace those two flags with `--load-format mistral`.

### Serving notes

- **Auto-detected quantization:** vLLM automatically selects `mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts` for Nano (MXFP8 trunk + MXFP4 routed experts) and `mistral_bf16_mxfp4_mxfp8_routed_experts` for Flash (BF16 trunk + MXFP4 routed experts).
- **KV cache:** defaults to `fp8_ds_mla` (`block_size=64`) for both models to halve KV-cache memory and maximize throughput. Pass `--kv-cache-dtype bfloat16` if you prefer full-precision KV cache.
- **1M context window:** at `--max-model-len 1048576`, 1× GB300 holds KV cache for ~27 concurrent full-length Nano requests, and 4× GB300 hold ~19 full-length Flash requests. Lower `--max-model-len` to free memory for higher concurrency (especially on 80 GB H100s). If you serve past a checkpoint's recorded `max_position_embeddings`, prefix the command with `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`.
- **Multi-token prediction (MTP):** 3 speculative tokens are built into both checkpoints and recommended for lower latency.
- **Reasoning & tool parsing:** `--reasoning-parser mistral` extracts `[THINK]...[/THINK]` traces into `message.reasoning` (omit it to keep reasoning inline inside `message.content`). `--tool-call-parser mistral --enable-auto-tool-choice` enables native OpenAI tool calling.
- **Expected startup logs:** `Error parsing config ... model_type` lines during startup are harmless — vLLM logs them before falling back to `params.json`.

The server listens on `http://localhost:8000` by default.

---

## Query the server

The server exposes an OpenAI-compatible API. The model ID is the path passed to `vllm serve` unless you set `--served-model-name`.

> [!NOTE]
> **Recommended sampling:** `temperature=1.0`, `top_p=1.0`, `min_p=0.005`. Lower `top_p` values such as `0.95` increase the chance of endless generations. `temperature` and `top_p` are already the server defaults; `min_p` is not, so pass it with each request, as in the examples below.
> **`reasoning_effort`:** accepts `"low"`, `"high"`, and `"max"` (defaults to `"low"` when omitted).

### Quick `curl` check

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./mistral-5-nano-mxfp4",
    "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
    "reasoning_effort": "high",
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005
  }'
```

<details>
<summary><strong>Python (OpenAI SDK) — Reasoning</strong></summary>

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
model = client.models.list().data[0].id

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "How many primes are there below 100?"}],
    extra_body={"reasoning_effort": "high", "min_p": 0.005},  # effort: "low", "high", or "max"
    temperature=1.0,
    top_p=1.0,
)

print("REASONING:\n", response.choices[0].message.reasoning)
print("CONTENT:\n", response.choices[0].message.content)
```

</details>

<details>
<summary><strong>Vision (Pixtral vision encoder)</strong></summary>

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./mistral-5-nano-mxfp4",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe this image."},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
      ]
    }],
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005
  }'
```

</details>

<details>
<summary><strong>Tool calling (Python OpenAI SDK)</strong></summary>

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
model = client.models.list().data[0].id

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "What is the weather in Paris right now?"}],
    tools=tools,
    tool_choice="auto",
    temperature=1.0,
    top_p=1.0,
    extra_body={"min_p": 0.005},
)

print(response.choices[0].message.tool_calls)
```

</details>

---

## Reference results

Indicative scores measured with this repository on GB300 (tensor parallelism only, `temperature=1.0`, `top_p=0.95` prior to the `top_p=1.0` recommendation, `reasoning_effort="high"`, MTP with 3 speculative tokens). Because this evaluation harness differs from Mistral's official benchmark pipeline, expect small variations.

| Model | GSM8K (`avg@4`) | AIME25 (`avg@8`) | AIME24 (`avg@8`) |
| --- | :---: | :---: | :---: |
| **Mistral 5 Nano** | 97.0 | 94.2 | 96.7 |
| **Mistral 5 Flash** | 97.6 | 93.8 | 99.2 |

---

## Known limitations

- **Tensor parallelism only:** decode-context, data, and expert parallelism have not been validated with these models yet.
- **Ongoing performance tuning:** Blackwell gets peak throughput from source-built FlashMLA SM100 + CuTe-DSL W4A8 kernels; Hopper runs via Humming + Triton kernels and optimization is ongoing.

---

## License

This fork, like upstream [vLLM](https://github.com/vllm-project/vllm), is licensed under the Apache License 2.0. See [LICENSE](LICENSE).
