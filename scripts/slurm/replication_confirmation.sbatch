#!/bin/bash
#SBATCH -J bias-cross-confirm
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 18:00:00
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
model="${1:?Provide a pinned replication model}"
training_array="${2:?Provide the completed training array ID}"
retry="${4:-}"
[[ "$training_array" =~ ^[0-9]+$ ]]
if [[ -n "$retry" ]]; then
    [[ "$retry" =~ ^[0-9]+$ && "$model" == *8 && "${3:-}" == --serial ]]
fi
batch=32
if [[ "$model" == *8 ]]; then batch=8; fi
if [[ -n "${CONFIRMATION_BATCH_SIZE:-}" ]]; then
    [[ "$CONFIRMATION_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]
    batch="$CONFIRMATION_BATCH_SIZE"
fi
nvidia-smi
run_seed() {
    local seed="$1" output="$2" source="" attempt
    local source_flags=()
    if [[ -n "$retry" && "$seed" -lt 3 ]]; then
        source=$(sacct -nP -X -j "$retry" --format=JobID,State |
            awk -F'|' -v task="$retry" '$1 == task && $2 == "COMPLETED" {print $1}')
        [[ -f "$project/results/replication-$source/$model/seed-$seed/manifest.json" ]]
        source_flags+=(--serial-source)
    else
        for attempt in {1..12}; do
            source=$(sacct -nP -X -j "$training_array" --format=JobID,JobIDRaw,State |
                awk -F'|' -v task="${training_array}_$seed" '$1 == task && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $2}')
            if [[ "$source" =~ ^[0-9]+$ ]]; then break; fi
            sleep 5
        done
        [[ -f "$project/results/replication-$source/$model/manifest.json" ]]
    fi
    [[ "$source" =~ ^[0-9]+$ ]]
    "$project/venv-cu124/bin/python" -m scripts.pilots.bbq_robustness --confirmation \
        --replication-model "$model" --source-job "$source" --seed-index "$seed" --batch-size "$batch" \
        --output "$output" "${source_flags[@]}"
}

run="$project/results/cross-confirmation-$model-$SLURM_JOB_ID"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    run_seed "$SLURM_ARRAY_TASK_ID" "$run"
else
    [[ "${3:-}" == --serial ]]
    mkdir "$run"
    for seed in {0..4}; do
        run_seed "$seed" "$run/seed-$seed"
    done
fi

