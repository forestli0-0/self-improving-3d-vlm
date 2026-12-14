#!/usr/bin/env bash
# Phase 1 Stage C: LoRA SFT on 1x 80GB GPU (A800/A100/H20) using ms-swift.
# Requires: pip install ms-swift peft transformers accelerate qwen-vl-utils

set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
DATASET_PATH="${DATASET_PATH:-dataset/processed/sft_multiturn.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-models/adapters/qwen3_vl_8b_sft_v1}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
swift sft \
  --model "${MODEL_ID}" \
  --train_type lora \
  --dataset "${DATASET_PATH}" \
  --torch_dtype bfloat16 \
  --num_train_epochs 4 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --lora_rank 32 \
  --lora_alpha 64 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --max_length 8192 \
  --save_steps 50 \
  --logging_steps 5 \
  --output_dir "${OUTPUT_DIR}"
