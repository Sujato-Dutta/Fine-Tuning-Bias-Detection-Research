#!/bin/bash
#SBATCH -J bias-bbq-check
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:55:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
export HF_HOME="$project/cache/huggingface"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
module load python3/3.9.7
hostname
nvidia-smi
kind="bbq-robustness"
if [[ "${1:-}" == --confirmation ]]; then
    kind="bbq-confirmation"
fi
"$project/venv-cu124/bin/python" -m scripts.pilots.bbq_robustness \
    --seed-index "${SLURM_ARRAY_TASK_ID:-0}" --output "$project/results/$kind-${SLURM_JOB_ID}" "$@"

