#!/bin/bash
#SBATCH -J bias-qwen-mitigation
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:55:00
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
mechanism="${1:?Specify the completed mechanism job ID}"
[[ "$mechanism" =~ ^[0-9]+$ ]]
shift
nvidia-smi
"$project/venv-cu124/bin/python" -m scripts.pilots.qwen_mitigation \
    --mechanism-run "results/mechanism-$mechanism" --output "results/mitigation-$SLURM_JOB_ID" "$@"
