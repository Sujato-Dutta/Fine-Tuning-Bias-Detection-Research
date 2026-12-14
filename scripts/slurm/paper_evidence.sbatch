#!/bin/bash
#SBATCH -J bias-paper-evidence
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:15:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -eo pipefail
umask 077
: "${SLURM_JOB_ID:?Run under Slurm on a compute node}"
project="${SCRATCH:?}/bias-detectors-research"
[[ "${SLURM_SUBMIT_DIR:?}" == "$project" ]]
cd "$project"
module load python3/3.9.7
run="${1:?Specify split scoring run ID}"
interaction="${2:?Specify scale interaction job ID}"
"$project/venv-cu124/bin/python" -m scripts.pilots.paper_final_tables --selectivity-array 3645665 --overhead-job 3645667 \
    --mitigation-array 3646775 --sbic-array 3646776 --generation-audit-job 3646774 \
    --scale-run "$run" --scale-interaction-job "$interaction" --output "results/final-paper-$SLURM_JOB_ID"
tar -C results -cf "paper-evidence-$SLURM_JOB_ID.tar" "final-paper-$SLURM_JOB_ID"
sha256sum "paper-evidence-$SLURM_JOB_ID.tar"
