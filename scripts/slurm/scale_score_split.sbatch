#!/bin/bash
#SBATCH -J bias-scale-split
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 10:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
printf '%s\n' 'be19ca31c6b3d11b34f30de5f7e00f870e6d3eadbe1ad08d6f7dd22aaae510d5  configs/bbq-confirmation-v1.json' | sha256sum --check
export HF_HOME="$project/cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
module load python3/3.9.7
model="${1:?Specify qwen8 or llama8}"
phase="${2:?Specify frozen or seed}"
run="${3:?Specify the verified A100 preflight ID}"
batch="${4:?Specify the verified batch size}"
if [[ "$model" == both && "$phase" == frozen ]]; then
    bash "scripts/slurm/scale_score_split.sbatch" qwen8 frozen "$run" "$batch"
    bash "scripts/slurm/scale_score_split.sbatch" llama8 frozen "$run" "${5:?Specify the Llama batch profile}"
    exit
fi
[[ "$model" == qwen8 || "$model" == llama8 ]]
[[ "$run" =~ ^[0-9]+$ && ( "$batch" == auto || "$batch" =~ ^[1-9][0-9]*$ ) ]]
root="results/cross-confirmation-$model-$run"
preflight="results/scale-score-preflight-$run/summary.json"
python="$project/venv-cu124/bin/python"
profile=$("$python" - "$preflight" "$model" "$batch" <<'PY'
import json
import sys
import torch

path, model, batch = sys.argv[1:]
with open(path, encoding="utf-8") as stream:
    report = json.load(stream)
spec = report["models"][model]
if batch == "auto":
    fixed = spec["fp32"]["8"]
    capped = spec["fp32"].get("32", {})
    use_capped = capped.get("passed") and (not fixed["passed"] or capped["seconds"] < .95 * fixed["seconds"])
    batch = "32" if use_capped else "8"
assert spec["fp32"][batch]["passed"]
assert spec["bf16"]["32"]["worst_case_peak_reserved_gib"] <= report["memory_gib"] - 1
assert spec["bf16"]["32"].get("finite", True)
assert report["config_sha256"] == "be19ca31c6b3d11b34f30de5f7e00f870e6d3eadbe1ad08d6f7dd22aaae510d5"
assert "A100" in torch.cuda.get_device_name(0)
assert torch.cuda.get_device_properties(0).total_memory / 2**30 >= report["memory_gib"] - .25
print(batch, spec["fp32"][batch].get("max_batch_tokens") or "none")
PY
)
read -r batch budget <<< "$profile"
runtime_flags=()
[[ "$budget" == none ]] || runtime_flags+=(--max-batch-tokens "$budget")
mkdir -p "$root"
nvidia-smi

case "$phase" in
    frozen)
        index=0
        output="$root/frozen"
        flags=(--frozen-only)
        ;;
    seed)
        index="${SLURM_ARRAY_TASK_ID:?Use the seed array index}"
        output="$root/seed-$index"
        flags=(--frozen-from "$root/frozen")
        ;;
    *) exit 2 ;;
esac
[[ "$index" =~ ^[0-4]$ ]]
source_flags=()
if [[ "$index" -lt 3 ]]; then
    source=3626138
    source_flags+=(--serial-source)
    source_dir="results/replication-$source/$model/seed-$index"
else
    source=$(sacct -nP -X -j "3625381_$index" --format=JobID,JobIDRaw,State |
        awk -F'|' -v job="3625381_$index" '$1 == job && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" { print $2 }')
    source_dir="results/replication-$source/$model"
fi
[[ "$source" =~ ^[0-9]+$ && -f "$source_dir/manifest.json" ]]
"$python" -m scripts.pilots.bbq_robustness --confirmation --replication-model "$model" \
    --source-job "$source" --seed-index "$index" --batch-size "$batch" --bf16-batch-size 32 --resume --output "$output" \
    "${source_flags[@]}" "${flags[@]}" "${runtime_flags[@]}"
