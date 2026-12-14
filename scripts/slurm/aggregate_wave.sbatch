#!/bin/bash
#SBATCH -J bias-wave-summary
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
module load python3/3.9.7
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
kind="${1:?Specify mechanism or mitigation}"
array="${2:?Provide the completed analysis array}"
[[ "$array" =~ ^[0-9]+$ ]]
case "$kind" in
    mechanism) expected=5 ;;
    mitigation) expected=3 ;;
    *) exit 2 ;;
esac
mapfile -t raw < <(sacct -nP -X -j "$array" --format=JobID,JobIDRaw,State |
    awk -F'|' -v task="$array" '$1 ~ ("^" task "_[0-4]$") && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $2}' | sort -u)
[[ "${#raw[@]}" == "$expected" ]]
paths=()
for id in "${raw[@]}"; do paths+=("results/$kind-wave-$id"); done
"$project/venv-cu124/bin/python" -m scripts.pilots.aggregate_wave "$kind" "${paths[@]}" --output "results/$kind-wave-summary-$array.json"
