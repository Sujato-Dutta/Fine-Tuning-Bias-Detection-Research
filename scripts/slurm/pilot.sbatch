#!/bin/bash
#SBATCH -J bias-pilot
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:50:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project_scratch="${SCRATCH:?}/bias-detectors-research"
if [[ "${SLURM_SUBMIT_DIR:?}" != "$project_scratch" ]]; then
    echo "Submit this job from $project_scratch" >&2
    exit 1
fi
cd "$project_scratch"
export HF_HOME="$project_scratch/cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
module load python3/3.9.7
model="${1:?Supply a model preset}"
output="$PWD/results/pilot-${model}-${SLURM_JOB_ID}"
mkdir -p "$output"
hostname
printf 'Slurm job %s\n' "$SLURM_JOB_ID"
nvidia-smi
python="$project_scratch/venv-cu124/bin/python"
"$python" -m pip freeze > "$output/packages.txt"
"$python" -m scripts.pilots.run --model "$model" --data-dir "$project_scratch/data" --output "$output"

