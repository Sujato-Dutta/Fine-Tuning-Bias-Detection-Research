#!/bin/bash
#SBATCH -J bias-targeted-checks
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
printf '%s\n' \
    'be19ca31c6b3d11b34f30de5f7e00f870e6d3eadbe1ad08d6f7dd22aaae510d5  configs/bbq-confirmation-v1.json' \
    '72d616335d41238c1a53df5ae6b70dd014dd39166aa16d9aee9e30dd4580c120  configs/causal-selectivity-20261205.json' \
    '8c4f6a94987f36bb8d90a9de2bbea5a80b98b4bafa301b37b700b75981c50601  configs/final-wave-matched-v2-20261204.json' | sha256sum --check
export HF_HOME="$project/cache/huggingface" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
module load python3/3.9.7
python="$project/venv-cu124/bin/python"
stage="${1:?Specify interface or strength}"
root="results/targeted-$stage-$SLURM_JOB_ID"
mkdir "$root"
nvidia-smi

case "$stage" in
    interface)
        generation=(3645525 3645592 3645648)
        frozen="results/final-matched-v2-llama-${generation[0]}"
        [[ -f "$frozen/C0.json" ]]
        for index in "${!generation[@]}"; do
            "$python" -m scripts.pilots.interface_generation_audit \
                --interfaces "results/compare-interfaces-3635473/$index-llama" \
                --generation "results/final-matched-v2-llama-${generation[index]}" \
                --frozen-generation "$frozen" --output "$root/$index"
        done
        ;;
    strength)
        mapfile -t ids < <(sacct -nP -X -j 3645665 --format=JobID,JobIDRaw,State |
            awk -F'|' '$1 ~ /^3645665_[0-4]$/ && $2 ~ /^[0-9]+$/ && $3 == "COMPLETED" {print $1, $2}' |
            sort -u | awk '{print $2}')
        [[ "${#ids[@]}" == 5 ]]
        inputs=()
        for index in "${!ids[@]}"; do
            inputs+=("$root/$index.json")
            "$python" -m scripts.pilots.component_strength run --seed-index "$index" \
                --source "results/selectivity-qwen-${ids[index]}" --output "$root/$index.json"
        done
        "$python" -m scripts.pilots.component_strength summary --inputs "${inputs[@]}" --output "$root/summary.json"
        ;;
    *)
        printf 'Unknown targeted stage %s\n' "$stage" >&2
        exit 2
        ;;
esac
