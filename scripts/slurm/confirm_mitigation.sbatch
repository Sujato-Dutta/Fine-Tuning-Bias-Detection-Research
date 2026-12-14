#!/bin/bash
#SBATCH -J bias-mitigation-confirm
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
export HF_HOME="$project/cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
module load python3/3.9.7
completed_ids() {
    sacct -nP -X -j "$1" --format=JobID,JobIDRaw,State |
        awk -F'|' -v array="$1" '$1 ~ ("^" array "_[0-4]$") && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $1, $2}' |
        sort -u | awk '{print $2}'
}
mapfile -t llama < <(completed_ids 3621695)
mapfile -t candidate < <(completed_ids 3632061)
[[ "${#llama[@]}" == 5 && "${#candidate[@]}" == 3 ]]
model="${1:?Specify qwen or llama}"
"$project/venv-cu124/bin/python" -m scripts.pilots.confirm_mitigation --model "$model" \
    --llama-sources "${llama[@]}" --candidate-sources "${candidate[@]}" --output "results/mitigation-confirm-$model-$SLURM_JOB_ID"
