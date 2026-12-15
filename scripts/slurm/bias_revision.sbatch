#!/bin/bash
#SBATCH -J bias-revision
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit this script to Slurm}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
export HF_HOME="$project/cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
module load python3/3.9.7
python="$project/venv-cu124/bin/python"
mode="${1:?Supply polarity, dose, fewshot, or summarize}"
model="${2:?Supply qwen, qwen8, llama or llama8}"
[[ "$model" =~ ^(qwen|llama)(8)?$ ]]

if [[ "$mode" == summarize ]]; then
    kind="${3:?Supply the experiment mode}"
    array="${4:?Supply the source job array}"
    [[ "$array" =~ ^[0-9]+$ && "$kind" =~ ^(polarity|dose|fewshot)$ ]]
    destination="results/revision-$kind-$model-$array"
    "$python" -m scripts.pilots.revision_experiments "$kind" \
        --summarize "$destination"/seed-{0..4} --output "$destination/summary.json"
    exit
fi

[[ "$mode" =~ ^(polarity|dose|fewshot)$ ]]
nvidia-smi
job="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
destination="results/revision-$mode-$model-$job"
mkdir -p "$destination"
run_seed() {
    local seed="$1" reference source source_job
    local args=()
    local qwen_refs=(3619894 3619895 3620590 3620596 3619487)
    case "$model" in
        qwen) reference="results/bbq-confirmation-${qwen_refs[$seed]}" ;;
        llama) reference="results/cross-confirmation-llama-3625400/seed-$seed" ;;
        qwen8|llama8)
            reference="results/cross-confirmation-$model-3649022/seed-$seed"
            args+=(--token-cap 3072)
            ;;
    esac
    source_job=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_job"])' "$reference/manifest.json")
    [[ "$source_job" =~ ^(followup|replication)-[0-9]+$ ]]
    source="results/$source_job/$model"
    if [[ "$source_job" == replication-3626138 ]]; then
        source="$source/seed-$seed"
    fi
    [[ -f "$source/manifest.json" && -f "$source/C3/adapter/adapter_model.safetensors" ]]
    "$python" -m scripts.pilots.revision_experiments "$mode" --source "$source" \
        --reference "$reference" --seed-index "$seed" --output "$destination/seed-$seed" "${args[@]}"
}

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    run_seed "$SLURM_ARRAY_TASK_ID"
else
    [[ "$mode" == fewshot ]]
    for seed in {0..4}; do run_seed "$seed"; done
    "$python" -m scripts.pilots.revision_experiments "$mode" \
        --summarize "$destination"/seed-{0..4} --output "$destination/summary.json"
fi
