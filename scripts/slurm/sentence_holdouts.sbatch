#!/bin/bash
#SBATCH -J bias-sentence-holdouts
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
export HF_HOME="$project/cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
module load python3/3.9.7
train="${1:?Provide the original completed Llama training array}"
[[ "$train" =~ ^[0-9]+$ ]]
mapfile -t ids < <(sacct -nP -X -j "$train" --format=JobID,JobIDRaw,State |
    awk -F'|' -v job="$train" '$1 ~ ("^" job "_[0-4]$") && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $1, $2}' |
    sort -u | awk '{print $2}')
[[ "${#ids[@]}" == 5 ]]
"$project/venv-cu124/bin/python" -m scripts.pilots.sentence_holdouts --llama-sources "${ids[@]}" \
    --output "results/sentence-holdouts-$SLURM_JOB_ID"
