#!/bin/bash
# Run on the Lonestar6 submission host from project scratch.
set -euo pipefail
umask 077
[[ "$PWD" == "${SCRATCH:?}/bias-detectors-research" ]]
old=3649060
qwen_array=3649061
llama_array=3649062
record=results/scale-parallel-jobs-3649022.txt
[[ ! -e "$record" && "$(squeue -h -j "$old" -o %T)" == PENDING ]]
[[ ! -e results/cross-confirmation-qwen8-3649022/frozen && ! -e results/cross-confirmation-llama8-3649022/frozen ]]
[[ "$(sacct -nPX -j 3649022 -o State)" == COMPLETED ]]

staged=()
original_blocked=false
arrays_changed=false
rollback() {
    local status=$?
    if [[ "$status" != 0 ]]; then
        if [[ "$arrays_changed" == true ]]; then
            scontrol update "JobId=$qwen_array" "Dependency=afterok:$old"
            scontrol update "JobId=$llama_array" "Dependency=afterok:$old"
        fi
        if [[ "$original_blocked" == true ]]; then scontrol update "JobId=$old" Dependency=; fi
        if [[ "${#staged[@]}" != 0 ]]; then scancel --state=PENDING "${staged[@]}"; fi
    fi
}
trap rollback EXIT

submit() {
    local id
    id=$(sbatch --parsable --hold -p gpu-a100-dev -c 16 -J "bias-frozen-$2" scripts/slurm/scale_frozen_parallel.sbatch "$2" |
        awk -F';' '/^[0-9]+(;[^;]+)?$/ {print $1}')
    [[ "$id" =~ ^[0-9]+$ ]]
    staged+=("$id")
    printf -v "$1" '%s' "$id"
}

dependency() {
    local details
    details=$(scontrol show job -o "$1")
    [[ "$details" == *'JobState=PENDING '* ]]
    printf '%s\n' "$details" | tr ' ' '\n' | awk -F= '$1 == "Dependency" {print $2}' | sed -E 's/\(unfulfilled\)//g'
}

submit qwen qwen8
submit llama llama8
for id in "$qwen" "$llama"; do [[ "$(squeue -h -j "$id" -o '%T %r')" == 'PENDING JobHeldUser' ]]; done
[[ "$(dependency "$old")" == '(null)' ]]
[[ "$(dependency "$qwen_array")" == "afterok:$old" && "$(dependency "$llama_array")" == "afterok:$old" ]]
scontrol update "JobId=$old" "Dependency=afterany:$qwen:$llama"
original_blocked=true
arrays_changed=true
scontrol update "JobId=$qwen_array" "Dependency=afterok:$qwen?afterok:$old"
scontrol update "JobId=$llama_array" "Dependency=afterok:$llama?afterok:$old"
[[ "$(dependency "$old")" =~ ^afterany:${qwen}(:|,afterany:)${llama}$ ]]
[[ "$(dependency "$qwen_array")" == "afterok:$qwen?afterok:$old" ]]
[[ "$(dependency "$llama_array")" == "afterok:$llama?afterok:$old" ]]
scontrol release "$qwen" "$llama"
trap - EXIT
printf 'qwen_frozen %s\nllama_frozen %s\n' "$qwen" "$llama" > "$record"
TZ=Asia/Kolkata squeue -j "$old,$qwen_array,$llama_array,$qwen,$llama" -o '%i %P %T %M %E %R'
