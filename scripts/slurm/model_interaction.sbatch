#!/bin/bash
#SBATCH -J bias-model-interaction
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:20:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
module load python3/3.9.7
mapfile -t ids < <(sacct -nP -X -j 3619487 --format=JobID,JobIDRaw,State |
    awk -F'|' '$1 ~ /^3619487_[0-4]$/ && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $1, $2}' |
    sort -u | awk '{print $2}')
[[ "${#ids[@]}" == 5 ]]
qwen=()
llama=()
for id in "${ids[@]}"; do qwen+=("results/bbq-confirmation-$id"); done
for seed in {0..4}; do llama+=("results/cross-confirmation-llama-3625400/seed-$seed"); done
scaled=()
if [[ $# == 1 ]]; then
    [[ "$1" =~ ^[0-9]+$ ]]
    qwen8=()
    llama8=()
    for seed in {0..4}; do
        qwen8+=("results/cross-confirmation-qwen8-$1/seed-$seed")
        llama8+=("results/cross-confirmation-llama8-$1/seed-$seed")
    done
    scaled=(--qwen8 "${qwen8[@]}" --llama8 "${llama8[@]}")
fi
"$project/venv-cu124/bin/python" -m scripts.pilots.model_interaction --qwen "${qwen[@]}" --llama "${llama[@]}" \
    "${scaled[@]}" --output "results/model-interaction-$SLURM_JOB_ID.json"
