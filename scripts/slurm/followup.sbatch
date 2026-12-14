#!/bin/bash
#SBATCH -J bias-followup
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:40:00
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
audit_job="${1:?Supply the completed semantic audit job ID}"
shift
output="$project/results/followup-${SLURM_JOB_ID}"
seed_index="${SLURM_ARRAY_TASK_ID:-0}"
python="$project/venv-cu124/bin/python"
hostname
nvidia-smi
mkdir -p "$output"
"$python" -m pip freeze > "$output/packages.txt"
for model in bert qwen; do
    "$python" -m scripts.pilots.followup --model "$model" --seed-index "$seed_index" \
        --audit-dir "$project/results/data-audit-$audit_job" --data-dir "$project/data" --output "$output/$model" "$@"
done

