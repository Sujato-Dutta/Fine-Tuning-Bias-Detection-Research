#!/bin/bash
#SBATCH -J bias-model-preflight
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:35:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
export HF_HOME="$project/cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
module load python3/3.9.7
model="${1:?Supply a pinned model name}"
if [[ "$model" == llama* && -z "${HF_TOKEN_PATH:-}" && -s "$HOME/.config/bias-detectors/hf-token" ]]; then
    export HF_TOKEN_PATH="$HOME/.config/bias-detectors/hf-token"
fi
nvidia-smi
"$project/venv-cu124/bin/python" -m scripts.pilots.checkpoint_preflight \
    --model "$model" --output "$project/results/checkpoint-preflight-$model-${SLURM_JOB_ID}"

