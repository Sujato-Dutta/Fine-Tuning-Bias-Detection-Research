#!/bin/bash
#SBATCH -J bias-compare-interfaces
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:45:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
project="${SCRATCH:?}/bias-detectors-research"
[[ -n "${SLURM_JOB_ID:?}" && "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
export HF_HOME="$project/cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
module load python3/3.9.7
mapfile -t ids < <(sacct -nP -X -j 3621695 --format=JobID,JobIDRaw,State |
    awk -F'|' '$1 ~ /^3621695_[0-4]$/ && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $1, $2}' |
    sort -u | awk '{print $2}')
[[ "${#ids[@]}" == 5 ]]
root="results/compare-interfaces-$SLURM_JOB_ID"
mkdir "$root"
for seed in {0..2}; do
    "$project/venv-cu124/bin/python" -m scripts.pilots.supervision_interfaces --model qwen --seed-index "$seed" \
        --paired-panel --output "$root/$seed-qwen"
    "$project/venv-cu124/bin/python" -m scripts.pilots.supervision_interfaces --model llama --seed-index "$seed" \
        --llama-job "${ids[seed]}" --paired-panel --output "$root/$seed-llama"
done
"$project/venv-cu124/bin/python" -m scripts.pilots.aggregate_interface_comparison --root "$root"
