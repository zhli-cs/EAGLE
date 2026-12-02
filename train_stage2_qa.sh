#!/bin/bash

# ---------------------------------------------------------------------------
# Stage 2 -- instruction tuning on Geo170K qa_tuning.json (GeoQA training set).
#   ViT                  : frozen base + LoRA (r=64, alpha=16) on all ViT Linear layers
#   mm_projector         : fully trainable
#   LLM (Vicuna-7B)      : fully trainable  (--freeze_backbone False)
# Starts from the stage-1 checkpoint.
# Usage:  bash train_stage2_qa.sh
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_DIR=$(cd "$(dirname "$0")" && pwd)
# under sbatch $0 is a spooled copy of the script: use the submit directory then
[[ -f ${REPO_DIR}/gllava/__init__.py ]] || REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "${REPO_DIR}"

DATA_DIR=${DATA_DIR:-${REPO_DIR}/playground/data}
STAGE1_DIR=${STAGE1_DIR:-${REPO_DIR}/checkpoints/eagle-7b-stage1}
VISION_TOWER=${VISION_TOWER:-openai/clip-vit-large-patch14-336}
OUTPUT_DIR=${OUTPUT_DIR:-${REPO_DIR}/checkpoints/eagle-7b-stage2}
NUM_GPUS=${NUM_GPUS:-4}
BATCH_SIZE=${BATCH_SIZE:-6}
REPORT_TO=${REPORT_TO:-tensorboard}   

if [[ ! -f ${DATA_DIR}/qa_tuning.json || ! -d ${DATA_DIR}/images ]]; then
    echo "ERROR: expected ${DATA_DIR}/qa_tuning.json and ${DATA_DIR}/images/ (Geo170K)" >&2
    exit 1
fi
if [[ ! -f ${STAGE1_DIR}/config.json ]]; then
    echo "ERROR: stage-1 checkpoint not found at ${STAGE1_DIR} (run train_stage1_alignment.sh first)" >&2
    exit 1
fi

MASTER_PORT=$(( 20000 + RANDOM % 20000 ))
deepspeed --num_gpus ${NUM_GPUS} --master_port ${MASTER_PORT} gllava/train/train_vision_lora_qa.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path ${STAGE1_DIR} \
    --version v1 \
    --data_path ${DATA_DIR}/qa_tuning.json \
    --image_folder ${DATA_DIR}/images \
    --vision_tower ${VISION_TOWER} \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --freeze_backbone False \
    --lora_vision True \
    --lora_r 64 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --use_img_aug \
    --white_bg \
    --translation_ratio 0.25 \
    --bf16 True \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs 2 \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 50000 \
    --save_total_limit 1 \
    --learning_rate 3e-5 \
    --mm_projector_lr 3e-5 \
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
