#!/bin/bash
# Run from the project scratch directory on a Lonestar6 submission host.
set -euo pipefail
umask 077
[[ "$PWD" == "${SCRATCH:?}/bias-detectors-research" ]]
action="${1:?Specify stage or activate}"
shift
preflight="${1:?Preflight job ID}"
[[ "$preflight" =~ ^[1-9][0-9]*$ ]]
record="results/scale-recovery-jobs-$preflight.txt"
original=3632057

verify_queue() {
    local job index details dependency normalized
    local -a expected=("" "" "$qwen_frozen" "$llama_frozen" "$qwen_array" "$llama_array" "$qwen_array:$llama_array" "$qwen_summary:$llama_summary:$interaction")
    for index in "${!staged[@]}"; do
        job="${staged[index]}"
        if [[ -z "${expected[index]}" ]]; then
            [[ "$(squeue -h -j "$job" -o '%T %r')" == 'PENDING JobHeldUser' ]]
        else
            details=$(scontrol show job -o "$job")
            [[ "$details" == *'JobState=PENDING '* ]]
            dependency=$(printf '%s\n' "$details" | tr ' ' '\n' | awk -F= '$1 == "Dependency" { print $2 }')
            normalized=$(printf '%s\n' "$dependency" | sed -E 's/_[*]//g; s/\(unfulfilled\)//g; s/,afterok:/:/g')
            [[ "$normalized" == "afterok:${expected[index]}" ]]
        fi
    done
    squeue -h -j "$(IFS=,; printf '%s' "${staged[*]}")" -o '%i %P %T %E %R'
}

if [[ "$action" == activate ]]; then
    [[ "$#" == 1 && -s "$record" ]]
    read -r qwen_frozen llama_frozen qwen_array llama_array qwen_summary llama_summary interaction evidence < "$record"
    staged=("$qwen_frozen" "$llama_frozen" "$qwen_array" "$llama_array" "$qwen_summary" "$llama_summary" "$interaction" "$evidence")
    for job in "${staged[@]}"; do [[ "$job" =~ ^[1-9][0-9]*$ ]]; done
    [[ "$(sacct -nPX -j "$preflight" -o State)" == COMPLETED ]]
    [[ -s "results/scale-score-preflight-$preflight/summary.json" ]]
    [[ "$(squeue -h -j "$original" -o %T)" == PENDING ]]
    [[ ! -e "results/cross-confirmation-qwen8-$original" && ! -e "results/cross-confirmation-llama8-$original" ]]
    verify_queue
    scancel --state=PENDING "$original"
    for attempt in {1..6}; do
        old_state=$(sacct -nPX -j "$original" -o State)
        [[ "$old_state" == CANCELLED* ]] && break
        [[ "$old_state" == PENDING ]] || exit 1
        sleep 2
    done
    [[ "$old_state" == CANCELLED* ]]
    scontrol release "$qwen_frozen"
    [[ "$llama_frozen" == "$qwen_frozen" ]] || scontrol release "$llama_frozen"
    scancel --state=PENDING 3632058 3632059 3635474 3646779
    printf 'Released scale run %s\n' "$preflight"
    exit
fi

[[ "$action" == stage && ! -e "$record" ]]
qwen_batch="${2:?Qwen batch size}"
llama_batch="${3:?Llama batch size}"
qwen_frozen_limit="${4:?Qwen frozen wall hours}"
llama_frozen_limit="${5:?Llama frozen wall hours}"
qwen_seed_limit="${6:?Qwen seed wall hours}"
llama_seed_limit="${7:?Llama seed wall hours}"
for argument in "$@"; do [[ "$argument" == auto || "$argument" =~ ^[1-9][0-9]*$ ]]; done
[[ "$#" == 7 ]]
for limit in "$qwen_frozen_limit" "$llama_frozen_limit" "$qwen_seed_limit" "$llama_seed_limit"; do [[ "$limit" -le 48 ]]; done
[[ "$(squeue -h -j "$original" -o %T)" == PENDING ]]
[[ ! -e "results/cross-confirmation-qwen8-$original" && ! -e "results/cross-confirmation-llama8-$original" ]]
[[ -n "$(squeue -h -j "$preflight" -o %T)" || "$(sacct -nPX -j "$preflight" -o State)" == COMPLETED ]]
check_checkpoint() {
    local source="$1" arm
    [[ -s "$source/manifest.json" ]]
    for arm in C3 C2-p19 C2-p53 C8-topic C4; do
        [[ -s "$source/$arm/adapter/adapter_model.safetensors" && -s "$source/$arm/adapter/adapter_config.json" ]]
    done
}
for model in qwen8 llama8; do
    for index in {0..2}; do
        check_checkpoint "results/replication-3626138/$model/seed-$index"
    done
    for job in 3625650 3625381; do check_checkpoint "results/replication-$job/$model"; done
done

staged=()
committed=false
cleanup() {
    if [[ "$committed" == false && "${#staged[@]}" -gt 0 ]]; then scancel --state=PENDING "${staged[@]}"; fi
}
trap cleanup EXIT

submit() {
    local variable="$1" response id
    shift
    response=$(sbatch --parsable "$@")
    id=$(printf '%s\n' "$response" | awk -F';' '/^[0-9]+(;[^;]+)?$/ {print $1}')
    [[ "$id" =~ ^[0-9]+$ ]]
    staged+=("$id")
    printf -v "$variable" '%s' "$id"
    printf '%s %s\n' "$variable" "$id"
}

small_jobs=$(squeue -h -r -u "$USER" -p gpu-a100-small -o '%i' | awk 'END { print NR }')
if [[ "$small_jobs" == 0 ]]; then
    submit qwen_frozen --hold -p gpu-a100-small -t "$qwen_frozen_limit:00:00" -J bias-qwen8-frozen scripts/slurm/scale_score_split.sbatch qwen8 frozen "$preflight" "$qwen_batch"
    submit llama_frozen --hold -p gpu-a100-small -t "$llama_frozen_limit:00:00" -J bias-llama8-frozen scripts/slurm/scale_score_split.sbatch llama8 frozen "$preflight" "$llama_batch"
else
    combined_limit=$((qwen_frozen_limit + llama_frozen_limit))
    [[ "$small_jobs" == 1 && "$combined_limit" -le 48 ]]
    submit qwen_frozen --hold -p gpu-a100-small -t "$combined_limit:00:00" -J bias-8b-frozen-pair scripts/slurm/scale_score_split.sbatch both frozen "$preflight" "$qwen_batch" "$llama_batch"
    llama_frozen="$qwen_frozen"
    staged+=("$llama_frozen")
fi
submit qwen_array -p gpu-a100-small -t "$qwen_seed_limit:00:00" --array=0-4%2 --dependency="afterok:$qwen_frozen" -J bias-qwen8-seeds scripts/slurm/scale_score_split.sbatch qwen8 seed "$preflight" "$qwen_batch"
submit llama_array -p gpu-a100-small -t "$llama_seed_limit:00:00" --array=0-4%2 --dependency="afterok:$llama_frozen" -J bias-llama8-seeds scripts/slurm/scale_score_split.sbatch llama8 seed "$preflight" "$llama_batch"
submit qwen_summary -p normal --dependency="afterok:$qwen_array" scripts/slurm/bbq_aggregate.sbatch "$preflight" --confirmation qwen8 --serial
submit llama_summary -p normal --dependency="afterok:$llama_array" scripts/slurm/bbq_aggregate.sbatch "$preflight" --confirmation llama8 --serial
submit interaction -p vm-small --dependency="afterok:$qwen_array:$llama_array" scripts/slurm/model_interaction.sbatch "$preflight"
submit evidence -p development --dependency="afterok:$qwen_summary:$llama_summary:$interaction" scripts/slurm/paper_evidence.sbatch "$preflight" "$interaction"

verify_queue
(IFS=' '; printf '%s\n' "${staged[*]}") > "$record"
committed=true
printf 'Staged scale run %s\n' "$preflight"
