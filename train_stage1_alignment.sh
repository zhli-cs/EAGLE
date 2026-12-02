#!/bin/bash

# ---------------------------------------------------------------------------
# Stage 1 -- geometric alignment on Geo170K alignment.json.
#   ViT (CLIP-L/14-336)  : fully trainable
#   mm_projector         : fully trainable
#   LLM (Vicuna-7B)      : frozen  (--freeze_backbone True)
# Initialised from LLaVA-1.5-7B. Paper setting: 1 GPU, batch 6, 1 epoch.
#
# Usage:  bash train_stage1_alignment.sh
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_DIR=$(cd "$(dirname "$0")" && pwd)
[[ -f ${REPO_DIR}/gllava/__init__.py ]] || REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "${REPO_DIR}"

DATA_DIR=${DATA_DIR:-${REPO_DIR}/playground/data}
BASE_MODEL=${BASE_MODEL:-liuhaotian/llava-v1.5-7b}
VISION_TOWER=${VISION_TOWER:-openai/clip-vit-large-patch14-336}
OUTPUT_DIR=${OUTPUT_DIR:-${REPO_DIR}/checkpoints/eagle-7b-stage1}
NUM_GPUS=${NUM_GPUS:-1}
BATCH_SIZE=${BATCH_SIZE:-6}
REPORT_TO=${REPORT_TO:-tensorboard}   

if [[ ! -f ${DATA_DIR}/alignment.json || ! -d ${DATA_DIR}/images ]]; then
    echo "ERROR: expected ${DATA_DIR}/alignment.json and ${DATA_DIR}/images/ (Geo170K)" >&2
    exit 1
fi

MASTER_PORT=$(( 20000 + RANDOM % 20000 ))
deepspeed --num_gpus ${NUM_GPUS} --master_port ${MASTER_PORT} gllava/train/train_vit.py \
    --deepspeed ./scripts/zero3.json \
    --model_name_or_path ${BASE_MODEL} \
    --version v1 \
    --data_path ${DATA_DIR}/alignment.json \
    --image_folder ${DATA_DIR}/images \
    --vision_tower ${VISION_TOWER} \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --freeze_backbone True \
    --bf16 True \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs 1 \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "no" \
    --save_strategy "epoch" \
    --save_total_limit 1 \
    --learning_rate 1e-5 \
    --mm_projector_lr 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to ${REPORT_TO}
