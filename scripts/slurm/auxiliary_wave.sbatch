#!/bin/bash
#SBATCH -J bias-auxiliary-wave
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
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
sbic=0
utility=0
"$project/venv-cu124/bin/python" -m scripts.pilots.sbframes_training --output "results/sbframes-$SLURM_JOB_ID" || sbic=$?
"$project/venv-cu124/bin/python" -m scripts.pilots.generative_utility --llama-sources "${ids[@]}" \
    --output "results/generative-utility-$SLURM_JOB_ID" || utility=$?
printf 'Social Bias Frames %s\nGenerative utility %s\n' "$sbic" "$utility"
[[ "$sbic" == 0 && "$utility" == 0 ]]
