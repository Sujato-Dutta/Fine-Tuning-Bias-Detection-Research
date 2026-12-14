#!/bin/bash
#SBATCH -J bias-data-audit
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
export HF_HOME="$project/cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
module load python3/3.9.7
hostname
nvidia-smi
"$project/venv-cu124/bin/python" -m scripts.pilots.data_audit --data-dir "$project/data" \
    --output "$project/results/data-audit-${SLURM_JOB_ID}" --original-manifest results/pilot-qwen-3615643/manifest.json

