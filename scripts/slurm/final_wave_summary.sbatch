#!/bin/bash
#SBATCH -J bias-final-summary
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
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
module load python3/3.9.7
stage="${1:?Specify the experiment}"
array="${2:?Specify its completed array ID}"
[[ "$array" =~ ^[0-9]+$ && "$stage" =~ ^(matched|matched-v2|geometry|mitigation|sbic)$ ]]
mapfile -t ids < <(sacct -nP -X -j "$array" --format=JobID,JobIDRaw,State |
    awk -F'|' -v job="$array" -v stage="$stage" '$1 ~ ("^" job "_[0-9]+$") && $2 ~ /^[0-9]+$/ &&
        ($3 == "COMPLETED" || (stage == "matched-v2" && $3 == "TIMEOUT")) {print $1, $2}' |
    sort -u | awk '{print $2}')
shopt -s nullglob
runs=()
for id in "${ids[@]}"; do
    case "$stage" in
        matched|matched-v2) runs+=("results/final-$stage-qwen-$id" "results/final-$stage-llama-$id");;
        geometry) runs+=("results/final-geometry-$id");;
        *)
            single="results/final-$stage-$id"
            if [[ -f "$single/manifest.json" ]]; then
                runs+=("$single")
            else
                runs+=("$single"-seed-*)
            fi
            ;;
    esac
done
[[ "${#runs[@]}" -gt 0 ]]
"$project/venv-cu124/bin/python" -m scripts.pilots.final_wave_summary "$stage" "${runs[@]}" \
    --output "results/final-$stage-summary-$array.json"
