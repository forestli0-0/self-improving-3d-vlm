#!/usr/bin/env bash
# Serve Qwen3-VL-8B-Instruct (base or with trained LoRA adapter) via vLLM on 1x80GB GPU.
# Usage:
#   Base model (Before): bash scripts/serve_vllm.sh
#   With LoRA (After):   LORA_PATH=experiments/grpo_qwen3_vl_8b/checkpoint-xxx bash scripts/serve_vllm.sh
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
PORT="${PORT:-8000}"
LORA_PATH="${LORA_PATH:-}"
LORA_NAME="${LORA_NAME:-qwen3_vl_8b_trained}"

EXTRA_ARGS=()
if [[ -n "${LORA_PATH}" ]]; then
  EXTRA_ARGS+=(--enable-lora --lora-modules "${LORA_NAME}=${LORA_PATH}" --max-lora-rank 32)
fi

vllm serve "${MODEL}" \
  --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --limit-mm-per-prompt '{"image": 6}' \
  "${EXTRA_ARGS[@]}"
