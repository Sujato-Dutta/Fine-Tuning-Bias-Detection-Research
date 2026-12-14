#!/bin/bash
#SBATCH -J bias-compare-geometry
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 05:30:00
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
mapfile -t ids < <(sacct -nP -X -j 3621695 --format=JobID,JobIDRaw,State |
    awk -F'|' '$1 ~ /^3621695_[0-4]$/ && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $1, $2}' |
    sort -u | awk '{print $2}')
[[ "${#ids[@]}" == 5 ]]
nvidia-smi
root="results/compare-geometry-$SLURM_JOB_ID"
mkdir "$root"
if [[ "${1:-}" == --smoke ]]; then
    "$project/venv-cu124/bin/python" -m scripts.pilots.compare_geometry --seed-index 0 --llama-job "${ids[0]}" --output "$root/seed-0" --smoke
else
    paths=()
    for index in {0..4}; do
        "$project/venv-cu124/bin/python" -m scripts.pilots.compare_geometry --seed-index "$index" --llama-job "${ids[index]}" \
            --output "$root/seed-$index"
        paths+=("$root/seed-$index")
    done
    "$project/venv-cu124/bin/python" -m scripts.pilots.aggregate_geometry_comparison "${paths[@]}" --output "$root/summary.json"
fi
