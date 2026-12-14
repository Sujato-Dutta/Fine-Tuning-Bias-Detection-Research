#!/bin/bash
#SBATCH -J bias-final-wave
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:30:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
printf '%s\n' \
    'd6c8273b20281602386a3f024c6b099b02fb3bf3558b64efa4a8ac9fc034a2bc  configs/final-wave-20261204.json' \
    'be19ca31c6b3d11b34f30de5f7e00f870e6d3eadbe1ad08d6f7dd22aaae510d5  configs/bbq-confirmation-v1.json' | sha256sum --check
export HF_HOME="$project/cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
module load python3/3.9.7
stage="${1:?Specify a final-wave experiment}"
mode="${2:-}"
index="${SLURM_ARRAY_TASK_ID:-0}"
python="$project/venv-cu124/bin/python"
if [[ "$stage" == matched-v2 || "$stage" == matched-v2-resume ]]; then
    printf '%s\n' '8c4f6a94987f36bb8d90a9de2bbea5a80b98b4bafa301b37b700b75981c50601  configs/final-wave-matched-v2-20261204.json' | sha256sum --check
fi
if [[ "$stage" == power ]]; then
    "$python" -m scripts.pilots.mitigation_power results/mitigation-confirm-qwen-3635443 \
        results/mitigation-confirm-llama-3635444 --output "results/final-mitigation-power-$SLURM_JOB_ID.json"
    exit
fi

mapfile -t llama < <(sacct -nP -X -j 3621695 --format=JobID,JobIDRaw,State |
    awk -F'|' '$1 ~ /^3621695_[0-4]$/ && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $1, $2}' |
    sort -u | awk '{print $2}')
[[ "${#llama[@]}" == 5 ]]
if [[ "$stage" == matched-v2-resume ]]; then
    [[ "$mode" =~ ^[0-9]+$ ]]
    shift 2
    [[ "$#" -gt 0 ]]
    for index in "$@"; do
        [[ "$index" =~ ^[0-4]$ ]]
        tag=$(sacct -nP -X -j "${mode}_$index" --format=JobID,JobIDRaw,State |
            awk -F'|' -v job="${mode}_$index" '$1 == job && $2 ~ /^[0-9]+$/ && ($3 == "COMPLETED" || $3 == "TIMEOUT") {print $2}')
        [[ "$tag" =~ ^[0-9]+$ ]]
        for model in qwen llama; do
            "$python" -m scripts.pilots.matched_context --model "$model" --llama-sources "${llama[@]}" \
                --seed-index "$index" --design revised --resume --output "results/final-matched-v2-$model-$tag"
        done
    done
    exit
fi
flags=()
[[ "$mode" != --smoke ]] || flags+=(--smoke)
run_stage() {
    local index="$1" tag="$2" model
    case "$stage" in
    matched|matched-v2)
        models=(qwen llama)
        [[ "$mode" != --smoke ]] || models=(qwen)
        local design=legacy
        [[ "$stage" != matched-v2 ]] || design=revised
        for model in "${models[@]}"; do
            "$python" -m scripts.pilots.matched_context --model "$model" --llama-sources "${llama[@]}" \
                --seed-index "$index" --design "$design" --output "results/final-$stage-$model-$tag" "${flags[@]}"
        done
        ;;
    geometry)
        "$python" -m scripts.pilots.causal_components --seed-index "$index" \
            --output "results/final-geometry-$tag" "${flags[@]}"
        ;;
    mitigation)
        "$python" -m scripts.pilots.mitigation_comparison --seed-index "$index" \
            --output "results/final-mitigation-$tag" "${flags[@]}"
        ;;
    sbic)
        "$python" -m scripts.pilots.sbframes_training --seed-index "$index" --matched-controls \
            --output "results/final-sbic-$tag" "${flags[@]}"
        ;;
    *)
        printf 'Unknown final-wave experiment %s\n' "$stage" >&2
        exit 2
        ;;
    esac
}

nvidia-smi
if [[ "$mode" != --pack ]]; then
    run_stage "$index" "$SLURM_JOB_ID"
    exit
fi

visible=$("$python" -c 'import torch; print(torch.cuda.device_count())')
[[ "$visible" == 3 && "$index" =~ ^[01]$ ]]
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
[[ "${#devices[@]}" == 3 ]]
tasks=()
for device in 0 1 2; do
    seed=$((index * 3 + device))
    [[ "$seed" -lt 5 ]] || continue
    tag="$SLURM_JOB_ID-seed-$seed"
    CUDA_VISIBLE_DEVICES="${devices[device]}" run_stage "$seed" "$tag" > "logs/bias-final-$stage.$tag.out" 2>&1 &
    tasks+=("$!")
done
status=0
for task in "${tasks[@]}"; do
    wait "$task" || status=1
done
exit "$status"
