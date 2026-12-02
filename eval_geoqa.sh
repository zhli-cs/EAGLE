#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
    echo "Usage: $0 <model_path> [temperature=0] [conv_mode]"
    exit 1
fi

REPO_DIR=$(cd "$(dirname "$0")" && pwd)
# under sbatch $0 is a spooled copy of the script: use the submit directory then
[[ -f ${REPO_DIR}/gllava/__init__.py ]] || REPO_DIR=${SLURM_SUBMIT_DIR:-$PWD}
cd "${REPO_DIR}"
export PYTHONPATH=${REPO_DIR}:${PYTHONPATH:-}

model_path=$1
temperature=${2:-0}
DATA_DIR=${DATA_DIR:-${REPO_DIR}/playground/data}
question_file=${DATA_DIR}/test_questions.jsonl
answer_file=${DATA_DIR}/test_answers.jsonl
image_folder=${DATA_DIR}/images/
N=${NUM_GPUS:-1}

detect_conv_mode() {
    local cfg="$1/config.json" model_type vocab
    [[ -f ${cfg} ]] || { echo "llava_v1"; return; }
    model_type=$(sed -n 's/.*"model_type"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "${cfg}" | head -1)
    vocab=$(sed -n 's/.*"vocab_size"[[:space:]]*:[[:space:]]*\([0-9]*\).*/\1/p' "${cfg}" | head -1)
    if [[ ${model_type} == *qwen* ]]; then echo "qwen_2_5"
    elif [[ -n ${vocab} && ${vocab} -ge 100000 ]]; then echo "llama_3_1"
    else echo "llava_v1"; fi
}
conv_mode=${3:-$(detect_conv_mode "${model_path}")}
echo "conv-mode=${conv_mode}, temperature=${temperature}, gpus=${N}"

run_id="${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)-$$}"
model_name=$(basename "${model_path%/}")
out_dir=${OUT_DIR:-${REPO_DIR}/results/geoqa}
mkdir -p "${out_dir}"
base_answer_path="${out_dir}/${model_name}_t${temperature}_${run_id}"

for (( chunk_id=0; chunk_id<N; chunk_id++ )); do
    CUDA_VISIBLE_DEVICES="${chunk_id}" python gllava/eval/model_vqa.py \
        --model-path "${model_path}" \
        --question-file "${question_file}" \
        --answers-file "${base_answer_path}_${chunk_id}.jsonl" \
        --image-folder "${image_folder}" \
        --num-chunks "${N}" --chunk-idx "${chunk_id}" \
        --temperature "${temperature}" \
        --conv-mode "${conv_mode}" &
done
wait

merged_file="${base_answer_path}_merged.jsonl"
: > "${merged_file}"
for (( i=0; i<N; i++ )); do
    cat "${base_answer_path}_${i}.jsonl" >> "${merged_file}"
    rm -f "${base_answer_path}_${i}.jsonl"
done

python scripts/geo_acc_calculate.py \
    --ground_truth_file "${answer_file}" \
    --predictions_file "${merged_file}" | tee "${base_answer_path}_acc.txt"
