#!/bin/bash
#SBATCH -J bias-mechanism-tests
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
export OMP_NUM_THREADS=2
"$project/venv-cu124/bin/python" -m unittest discover -s tests -p test_mechanisms.py -v

