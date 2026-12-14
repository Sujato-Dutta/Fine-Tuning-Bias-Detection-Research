#!/bin/bash
#SBATCH -J bias-scale-train-retry
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
export HF_HOME="$project/cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
module load python3/3.9.7
nvidia-smi
visible=$("$project/venv-cu124/bin/python" -c 'import torch; print(torch.cuda.device_count())')
[[ "$visible" == 2 ]]
IFS=, read -r first second <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
[[ -n "$first" && -n "$second" && "$first" != "$second" ]]

train_family() {
    local model="$1" gpu="$2" seed
    export CUDA_VISIBLE_DEVICES="$gpu"
    for seed in 0 1 2; do
        "$project/venv-cu124/bin/python" -m scripts.pilots.followup --model "$model" --seed-index "$seed" \
            --audit-dir "$project/results/data-audit-3617312" --data-dir "$project/data" \
            --output "$project/results/replication-$SLURM_JOB_ID/$model/seed-$seed" || return "$?"
    done
}

train_family qwen8 "$first" > "logs/bias-scale-train-retry-qwen8.$SLURM_JOB_ID.out" 2>&1 &
qwen=$!
train_family llama8 "$second" > "logs/bias-scale-train-retry-llama8.$SLURM_JOB_ID.out" 2>&1 &
llama=$!
qwen_status=0
llama_status=0
wait "$qwen" || qwen_status=$?
wait "$llama" || llama_status=$?
printf 'Qwen3-8B-Base %s\nLlama 3.1-8B Base %s\n' "$qwen_status" "$llama_status"
[[ "$qwen_status" == 0 && "$llama_status" == 0 ]]
