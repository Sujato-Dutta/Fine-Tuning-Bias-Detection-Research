#!/bin/bash
#SBATCH -J bias-scale-train
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:30:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
export HF_HOME="$project/cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
module load python3/3.9.7
seed="${SLURM_ARRAY_TASK_ID:?Submit a five-seed job array}"
for model in qwen8 llama8; do
    if [[ "$model" == llama8 ]]; then
        export HF_TOKEN_PATH="$HOME/.config/bias-detectors/hf-token"
    fi
    "$project/venv-cu124/bin/python" -m scripts.pilots.followup --model "$model" --seed-index "$seed" \
        --audit-dir "$project/results/data-audit-3617312" --data-dir "$project/data" \
        --output "$project/results/replication-${SLURM_JOB_ID}/$model"
done

