#!/bin/bash
#SBATCH -J bias-bbq-summary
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
module load python3/3.9.7
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=2
array="${1:?Specify the completed robustness array ID}"
[[ "$array" =~ ^[0-9]+$ ]]
shift
kind="bbq-robustness"
flags=()
if [[ "${1:-}" == --confirmation ]]; then
    kind="bbq-confirmation"
    flags+=(--confirmation)
    shift
    if [[ -n "${1:-}" ]]; then
        case "$1" in llama|llama8|qwen8) kind="cross-confirmation-$1";; *) exit 2;; esac
        shift
    fi
fi
runs=()
if [[ "$kind" == cross-confirmation-* && "$#" == 1 && "$1" == --serial ]]; then
    for seed in {0..4}; do
        runs+=("$project/results/$kind-$array/seed-$seed")
    done
else
    [[ $# == 0 ]]
    mapfile -t ids < <(sacct -nP -X -j "$array" --format=JobID,JobIDRaw,State | awk -F'|' -v job="$array" \
        '$1 ~ ("^" job "_[0-4]$") && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $2}' | sort -u)
    [[ ${#ids[@]} == 5 ]]
    for id in "${ids[@]}"; do
        runs+=("$project/results/$kind-$id")
    done
fi
"$project/venv-cu124/bin/python" -m scripts.pilots.aggregate_bbq_robustness \
    --output "$project/results/$kind-summary-$array.json" "${flags[@]}" "${runs[@]}"

