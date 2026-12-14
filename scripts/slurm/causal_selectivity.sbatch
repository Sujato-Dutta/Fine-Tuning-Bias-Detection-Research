#!/bin/bash
#SBATCH -J bias-selectivity
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:30:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
printf '%s\n' \
    'be19ca31c6b3d11b34f30de5f7e00f870e6d3eadbe1ad08d6f7dd22aaae510d5  configs/bbq-confirmation-v1.json' \
    '72d616335d41238c1a53df5ae6b70dd014dd39166aa16d9aee9e30dd4580c120  configs/causal-selectivity-20261205.json' | sha256sum --check
export HF_HOME="$project/cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
module load python3/3.9.7
python="$project/venv-cu124/bin/python"

completed_ids() {
    sacct -nP -X -j "$1" --format=JobID,JobIDRaw,State |
        awk -F'|' -v job="$1" '$1 ~ ("^" job "_[0-4]$") && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $1, $2}' |
        sort -u | awk '{print $2}'
}

if [[ "${1:-}" == summary ]]; then
    array="${2:?Provide the completed selectivity array}"
    [[ "$array" =~ ^[0-9]+$ ]]
    mapfile -t ids < <(completed_ids "$array")
    [[ "${#ids[@]}" == 5 ]]
    qwen=() llama=()
    for id in "${ids[@]}"; do
        qwen+=("results/selectivity-qwen-$id")
        llama+=("results/selectivity-llama-$id")
    done
    "$python" -m scripts.pilots.selectivity_summary --qwen "${qwen[@]}" --llama "${llama[@]}" \
        --output "results/causal-selectivity-summary-$array.json"
    exit
fi

mapfile -t llama < <(completed_ids 3621695)
[[ "${#llama[@]}" == 5 ]]
index="${SLURM_ARRAY_TASK_ID:-0}"
qwen_options=() options=()
if [[ "${1:-}" == --smoke ]]; then
    options+=(--smoke)
else
    mapfile -t prior < <(completed_ids 3642775)
    [[ "${#prior[@]}" == 5 ]]
    qwen_options+=(--reuse-geometry "results/final-geometry-${prior[index]}/summary.json")
fi
nvidia-smi
for model in qwen llama; do
    extra=()
    [[ "$model" != qwen ]] || extra=("${qwen_options[@]}")
    "$python" -m scripts.pilots.causal_components --model "$model" --selectivity --llama-sources "${llama[@]}" \
        --seed-index "$index" --output "results/selectivity-$model-$SLURM_JOB_ID" "${options[@]}" "${extra[@]}"
done
