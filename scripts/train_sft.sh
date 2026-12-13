#!/usr/bin/env bash
# Stage-1 cold-start LoRA SFT on `data/interactive_sft.jsonl`.
# Saves the LoRA adapter to OUTPUT_DIR and merges it into MERGE_DIR for Stage-2 GRPO.
#
# Usage:
#   MODEL_NAME_OR_PATH=/path/to/Qwen2.5-VL-3B-Instruct bash scripts/train_sft.sh

set -euo pipefail

# ---- paths (override via environment variables) --------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
R1V_DIR="${REPO_ROOT}/R1-V/src/r1-v"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/InquireMobile}"       # see data/README.md
TRAIN_FILE="${TRAIN_FILE:-data/interactive_sft.jsonl}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/checkpoints/Qwen2.5-VL-3B-Inquire-Stage1}"
MERGE_DIR="${MERGE_DIR:-${OUTPUT_DIR}/checkpoint-merge}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-${R1V_DIR}/local_scripts/zero2.json}"
NUM_GPUS="${NUM_GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-38122}"

export LOG_PATH="${LOG_PATH:-${REPO_ROOT}/logs/train_sft.log}"
mkdir -p "$(dirname "${LOG_PATH}")" "${OUTPUT_DIR}"

cd "${R1V_DIR}/src/open_r1"
torchrun --nproc_per_node "${NUM_GPUS}" --nnodes 1 --node_rank 0 \
         --master_addr 127.0.0.1 --master_port "${MASTER_PORT}" \
        sft_interactive.py \
        --output_dir "${OUTPUT_DIR}" \
        --merge_and_save_dir "${MERGE_DIR}" \
        --model_name_or_path "${MODEL_NAME_OR_PATH}" \
        --deepspeed "${DEEPSPEED_CONFIG}" \
        --dataset_name mock \
        --data_root "${DATA_ROOT}" \
        --train_file "${TRAIN_FILE}" \
        --use_peft true \
        --lora_r 8 \
        --lora_alpha 16 \
        --lora_target_modules all-linear \
        --learning_rate 1.0e-4 \
        --num_train_epochs 2 \
        --lr_scheduler_type cosine \
        --warmup_ratio 0.1 \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 8 \
        --max_seq_length 10240 \
        --max_pixels 1003520 \
        --logging_steps 10 \
        --save_steps 50 \
        --bf16 true \
        --torch_dtype bfloat16 \
        --gradient_checkpointing true \
        --attn_implementation flash_attention_2 \
        --report_to none \
        2>&1 | tee -a "${LOG_PATH}"
