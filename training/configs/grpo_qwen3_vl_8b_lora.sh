#!/usr/bin/env bash
# Phase 1 Stage D: Multi-Turn GRPO Policy Optimization on 1x 80GB GPU (A800/A100/H20)
# using ms-swift + vLLM rollout + LoRA (shares frozen base as reference via disable_adapter).
#
# NOTE: Before launching, wire BlenderMultiTurnEnvAdapter into a swift MultiTurnScheduler
# plugin file and pass via --external_plugins.

set -euo pipefail

SFT_ADAPTER="${SFT_ADAPTER:-models/adapters/qwen3_vl_8b_sft_v1}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-8B-Instruct}"
RL_DATASET="${RL_DATASET:-dataset/processed/rl_prompts.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-models/adapters/qwen3_vl_8b_grpo_v1}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
swift rlhf \
  --rlhf_type grpo \
  --model "${MODEL_ID}" \
  --adapters "${SFT_ADAPTER}" \
  --train_type lora \
  --dataset "${RL_DATASET}" \
  --torch_dtype bfloat16 \
  --num_generations 4 \
  --max_completion_length 1024 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 5e-6 \
  --beta 0.04 \
  --lora_rank 32 \
  --lora_alpha 64 \
  --gradient_checkpointing true \
  --use_vllm true \
  --vllm_gpu_memory_utilization 0.45 \
  --max_steps 80 \
  --save_steps 20 \
  --logging_steps 1 \
  --output_dir "${OUTPUT_DIR}"
