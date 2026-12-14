#!/bin/bash
#SBATCH -J bias-interface-tradeoff
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:20:00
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
model="${1:?Specify qwen or llama}"
[[ "$model" == qwen || "$model" == llama ]]
sources=(3625530 3625571 3625596)
root="results/interface-tradeoff-$model-$SLURM_JOB_ID"
nvidia-smi
for index in "${!sources[@]}"; do
    "$project/venv-cu124/bin/python" -m scripts.pilots.interface_tradeoff --model "$model" --seed-index "$index" \
        --llama-job "${sources[index]}" --output "$root/seed-$index"
done
