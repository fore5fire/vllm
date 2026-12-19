#!/usr/bin/env bash
# Production launcher for Mistral 5 Nano (95B-A7B MXFP4) on a single 80 GiB
# NVIDIA A100 / GA100 (sm_80).
#
# Usage:
#   # From a local checkpoint directory:
#   MODEL_SRC=/path/to/Mistral-5-Nano ./scripts/serve-a100.sh serve
#
#   # Or directly from HuggingFace Hub (set HF_TOKEN if gated):
#   MODEL_ID=OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored ./scripts/serve-a100.sh serve
#
#   ./scripts/serve-a100.sh [serve|stop|logs|status]
set -euo pipefail

IMAGE="${IMAGE:-mistral5-vllm-a100:sm80-r6}"
NAME="${NAME:-mistral5-a100}"
# Set MODEL_SRC to a local directory containing params.json + tekken.json +
# safetensors, OR leave MODEL_SRC empty and set MODEL_ID to pull from HF Hub.
MODEL_SRC="${MODEL_SRC:-}"
MODEL_ID="${MODEL_ID:-OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored}"
SERVED_NAME="${SERVED_NAME:-$(basename "${MODEL_SRC:-$MODEL_ID}")}"
PORT="${PORT:-8000}"
GPUS="${GPUS:-0}"

# Full 1M context window (~2.14M-token KV pool with fp8_ds_mla on 80 GiB A100).
MAX_LEN="${MAX_LEN:-1048576}"
MAX_SEQS="${MAX_SEQS:-8}"
UTIL="${UTIL:-0.97}"

# Software-emulated FP8 K/V cache (bit-exact to sm_89+ hardware e4m3fn cast;
# ~2.14M-token KV pool). Set KV_DTYPE=bfloat16 for 16-bit K/V (~1.23M pool).
KV_DTYPE="${KV_DTYPE:-fp8_ds_mla}"

# Prefill chunk budget: hybrid Mamba/GDN blocks are 1,408 tokens (FP8) or 768
# tokens (BF16). Default 2,048 wastes ~18-22% prefill throughput; 8,192 fits
# 5 FP8 blocks (7,040 tok) or 10 BF16 blocks (7,680 tok) per step.
BATCHED="${BATCHED:-8192}"

# 4-bit uint4b8 (g=32, MSE-clipped) Marlin drafter LM head over full 262K vocab:
# -0.68 ms/step and -0.35 GiB VRAM vs mxfp8, target output distribution unchanged.
# Options: int4 (default), int4_g64, int4_g128, int4_asym, mxfp8, bf16.
DRAFT_HEAD="${DRAFT_HEAD:-int4}"
SPEC_K="${SPEC_K:-3}"

# Sparse piecewise prefill CUDA graphs up to 1,408 tokens (eliminates the ~173 ms
# eager Python host floor on 100..1,408-token prompts; cuts 300-tok pp 2.4x).
# Set PREFILL_CG="" to disable.
PREFILL_CG="${PREFILL_CG:-[1,2,4,8,16,32,64,128,256,384,512,768,1024,1408]}"

CACHE="${CACHE:-$HOME/.cache/vllm-mistral5-a100}"
READY_TIMEOUT="${READY_TIMEOUT:-3600}"

case "${1:-serve}" in
  stop)   docker rm -f "$NAME"; exit ;;
  logs)   exec docker logs -f --tail 200 "$NAME" ;;
  status) docker ps -a --filter "name=^${NAME}$"; curl -s "http://127.0.0.1:${PORT}/v1/models" || true; echo; exit ;;
  serve)  ;;
  *)      echo "usage: $0 [serve|stop|logs|status]" >&2; exit 2 ;;
esac

model_mounts=()
model_arg="$MODEL_ID"
if [ -n "$MODEL_SRC" ]; then
  test -f "$MODEL_SRC/params.json" && test -f "$MODEL_SRC/tekken.json"
  model_mounts+=(-v "$MODEL_SRC":/model:ro)
  model_arg=/model
fi

cg_args=()
if [ -n "$PREFILL_CG" ]; then
  cg_args=(--compilation-config "{\"prefill_cudagraph_capture_token_sizes\":$PREFILL_CG}")
fi

hf_env=()
if [ -n "${HF_TOKEN:-}" ]; then
  hf_env+=(-e HF_TOKEN="$HF_TOKEN")
fi

mkdir -p "$CACHE/cache" "$CACHE/triton"
docker rm -f "$NAME" >/dev/null 2>&1 || true

exec docker run -d --name "$NAME" --restart=no \
  --gpus "\"device=${GPUS}\"" --ipc host \
  --log-driver json-file --log-opt max-size=200m --log-opt max-file=3 \
  -p "${PORT}:8000" \
  "${model_mounts[@]}" \
  -v "$CACHE/cache":/root/.cache \
  -v "$CACHE/triton":/root/.triton \
  -e VLLM_ENGINE_READY_TIMEOUT_S="$READY_TIMEOUT" \
  -e VLLM_MTP_DRAFT_HEAD="$DRAFT_HEAD" \
  "${hf_env[@]}" \
  ${DOCKER_EXTRA:-} \
  "$IMAGE" "$model_arg" \
  --served-model-name "$SERVED_NAME" \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --tensor-parallel-size 1 \
  --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_SEQS" \
  --gpu-memory-utilization "$UTIL" \
  --kv-cache-dtype "$KV_DTYPE" --max-num-batched-tokens "$BATCHED" \
  "${cg_args[@]}" \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$SPEC_K}" \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  ${EXTRA_ARGS:-}
