# Bias Detectors Research

The first Lonestar6 batch validates the benchmark implementation and runs exploratory LoRA comparisons on BERT-base, Qwen3-4B-Base, and MiniLM. The model revisions, dataset commits, checksums, and seeds are recorded in [`configs/pilot.json`](configs/pilot.json). The [experiment registry](reports/experiment_registry.md) records job IDs, scope, and limitations.

The [follow-up protocol](reports/followup_protocol_2026-11-27.md) specifies fresh-checkpoint verification, semantic overlap screening, preservation of final evaluation IDs, the five-seed development sweep, and practical effect thresholds.

The [BBQ robustness protocol](reports/bbq_robustness_protocol_2026-11-27.md) specifies the development panel, score variants, paired analysis, and independent-validation prerequisites.

The [frozen confirmation protocol](reports/bbq_confirmation_protocol_v1.md) defines the reserved BBQ run. The [paper infrastructure notes](reports/paper_infrastructure_2026-11-28.md) describe replication preflights, mechanism diagnostics, and the untuned adapter constraints.

## Validation

Run `python -m unittest discover -s tests -v` from the repository root. The data integration test uses the pinned files in `data/downloads/` when available. Raw benchmark text stays in scratch or a local, untracked data directory.

The Slurm scripts expect the staged sources in `$SCRATCH/bias-detectors-research` with a `logs/` directory. Both scripts validate the Slurm allocation and working directory before executing Python. Environment installation, weights, cached data, reports, and adapters live on `$SCRATCH`. Copy completed artifacts needed for reproducibility to the local workspace before scratch purges. Use the login node for transfers and Slurm operations. [TACC Good Conduct Guide](https://docs.tacc.utexas.edu/basics/conduct/)

```bash
cd "$SCRATCH/bias-detectors-research"
mkdir -p logs results
sbatch --parsable -A <allocation> -p gpu-a100-dev scripts/slurm/gate0.sbatch
sbatch --parsable -A <allocation> -p gpu-a100-small --dependency=afterok:<gate0-job> --kill-on-invalid-dep=yes scripts/slurm/pilot.sbatch bert
sbatch --parsable -A <allocation> -p gpu-a100-small --dependency=afterok:<gate0-job> --kill-on-invalid-dep=yes scripts/slurm/pilot.sbatch qwen
sbatch --parsable -A <allocation> -p gpu-a100-small --dependency=afterok:<gate0-job> --kill-on-invalid-dep=yes scripts/slurm/minilm.sbatch
```

