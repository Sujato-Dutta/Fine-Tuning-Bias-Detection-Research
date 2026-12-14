#!/bin/bash
#SBATCH -J bias-aux-alignment
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:10:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
project="${SCRATCH:?}/bias-detectors-research"
[[ -n "${SLURM_JOB_ID:?}" && "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
export HF_HOME="$project/cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
module load python3/3.9.7
nvidia-smi
"$project/venv-cu124/bin/python" -m scripts.pilots.alignment_development --output "results/aux-alignment-$SLURM_JOB_ID"
