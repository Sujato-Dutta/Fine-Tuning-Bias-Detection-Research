#!/bin/bash
#SBATCH -J bias-adapt-audit
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:15:00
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
output="$project/results/adapter-audit-${SLURM_JOB_ID}"
python="$project/venv-cu124/bin/python"
hostname
nvidia-smi
status=0
"$python" -m scripts.pilots.adapter_audit --model bert --data-dir "$project/data" --original results/pilot-bert-3615642 --output "$output/bert" || status=1
"$python" -m scripts.pilots.adapter_audit --model qwen --data-dir "$project/data" --original results/pilot-qwen-3615643 --output "$output/qwen" || status=1
exit "$status"

