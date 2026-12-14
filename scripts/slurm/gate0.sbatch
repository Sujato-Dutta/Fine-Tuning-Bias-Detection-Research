#!/bin/bash
#SBATCH -J bias-gate0
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:45:00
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
output="$PWD/results/gate0-${SLURM_JOB_ID}"
mkdir -p "$output" "$project_scratch"/{cache,data}
export HF_HOME="$project_scratch/cache/huggingface"
export PIP_CACHE_DIR="$project_scratch/cache/pip"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
module load python3/3.9.7
hostname
printf 'Slurm job %s\n' "$SLURM_JOB_ID"
nvidia-smi
venv="$project_scratch/venv-cu124"
python3 -m venv "$venv"
python="$venv/bin/python"
"$python" -m pip install --disable-pip-version-check 'torch==2.6.0+cu124' --index-url https://download.pytorch.org/whl/cu124
"$python" -m pip install --disable-pip-version-check -r requirements.txt
"$python" -m pip freeze > "$output/packages.txt"
"$python" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.version.cuda, torch.cuda.is_bf16_supported()); assert torch.isfinite(torch.ones(32, 32, device="cuda") @ torch.ones(32, 32, device="cuda")).all()'
"$python" -m scripts.pilots.gate0 --data-dir "$project_scratch/data" --output "$output"

