#!/bin/bash
#SBATCH -J bias-scale-frozen-parallel
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:55:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
printf '%s\n' 'be19ca31c6b3d11b34f30de5f7e00f870e6d3eadbe1ad08d6f7dd22aaae510d5  configs/bbq-confirmation-v1.json' | sha256sum --check
export HF_HOME="$project/cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
module load python3/3.9.7
python="$project/venv-cu124/bin/python"
model="${1:?Specify qwen8 or llama8}"
[[ "$model" == qwen8 || "$model" == llama8 ]]
run=3649022
root="results/cross-confirmation-$model-$run"
[[ ! -e "$root/frozen" ]]
parts="$root/frozen-parts-$SLURM_JOB_ID"
mkdir -p "$parts"
IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
[[ "${#gpus[@]}" == 3 ]]
"$python" - "$model" <<'PY'
import json
import sys
import torch

with open("results/scale-score-preflight-3649022/summary.json", encoding="utf-8") as stream:
    report = json.load(stream)
model = report["models"][sys.argv[1]]
assert model["fp32"]["32"]["passed"] and model["fp32"]["32"]["max_batch_tokens"] == 3072
assert model["bf16"]["32"]["passed"]
assert torch.cuda.device_count() == 3
for i in range(3):
    gpu = torch.cuda.get_device_properties(i)
    assert "A100" in gpu.name and gpu.total_memory / 2**30 >= report["memory_gib"] - .25
PY
common=(--confirmation --replication-model "$model" --source-job 3626138 --serial-source --seed-index 0
        --batch-size 32 --bf16-batch-size 32 --max-batch-tokens 3072 --frozen-only)
pids=()
for i in {0..2}; do
    CUDA_VISIBLE_DEVICES="${gpus[i]}" "$python" -m scripts.pilots.bbq_robustness "${common[@]}" \
        --frozen-precision fp32 --frozen-shard "$i" 3 --output "$parts/fp32-$i" > "$parts/fp32-$i.log" 2>&1 &
    pids+=("$!")
done
wait "${pids[0]}"
CUDA_VISIBLE_DEVICES="${gpus[0]}" "$python" -m scripts.pilots.bbq_robustness "${common[@]}" \
    --frozen-precision bf16 --output "$parts/bf16" > "$parts/bf16.log" 2>&1 &
bf16="$!"
wait "${pids[1]}"
wait "${pids[2]}"
wait "$bf16"
"$python" -m scripts.pilots.assemble_frozen_scores --parts "$parts" --output "$root/frozen"
