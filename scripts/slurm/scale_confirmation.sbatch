#!/bin/bash
#SBATCH -J bias-scale-confirm
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 47:45:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
training="${1:?Specify the completed 8B development array}"
retry="${2:-}"
[[ "$training" =~ ^[0-9]+$ ]]
module load python3/3.9.7
visible=$("$project/venv-cu124/bin/python" -c 'import torch; print(torch.cuda.device_count())')
[[ "$visible" == 2 ]]
IFS=, read -r first second <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
[[ -n "$first" && -n "$second" ]]
export CONFIRMATION_BATCH_SIZE=32
CUDA_VISIBLE_DEVICES="$first" bash scripts/slurm/replication_confirmation.sbatch qwen8 "$training" --serial "$retry" \
    > "logs/bias-scale-confirm-qwen8.$SLURM_JOB_ID.out" 2>&1 &
qwen=$!
CUDA_VISIBLE_DEVICES="$second" bash scripts/slurm/replication_confirmation.sbatch llama8 "$training" --serial "$retry" \
    > "logs/bias-scale-confirm-llama8.$SLURM_JOB_ID.out" 2>&1 &
llama=$!
qwen_status=0
llama_status=0
wait "$qwen" || qwen_status=$?
wait "$llama" || llama_status=$?
printf 'Qwen3-8B-Base %s\nLlama 3.1-8B Base %s\n' "$qwen_status" "$llama_status"
[[ "$qwen_status" == 0 && "$llama_status" == 0 ]]
