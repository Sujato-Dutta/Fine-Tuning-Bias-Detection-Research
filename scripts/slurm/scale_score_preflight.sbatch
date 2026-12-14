#!/bin/bash
#SBATCH -J bias-a100-score-check
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:25:00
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
nvidia-smi
"$project/venv-cu124/bin/python" -m scripts.pilots.scale_score_preflight --retry 3626138 --output "results/scale-score-preflight-$SLURM_JOB_ID" "$@"
