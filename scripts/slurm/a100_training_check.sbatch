#!/bin/bash
#SBATCH -J bias-8b-a100-memory
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:25:00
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
root="results/a100-training-check-$SLURM_JOB_ID"
mkdir "$root"
nvidia-smi
python="$project/venv-cu124/bin/python"
original_status=0
"$python" -m scripts.pilots.a100_training_check --mode original --output "$root/original.json" || original_status=$?
printf 'Original training exit status %s\n' "$original_status"
"$python" -m scripts.pilots.a100_training_check --mode checkpointed --output "$root/checkpointed.json"
