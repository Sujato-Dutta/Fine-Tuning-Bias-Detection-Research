# Lonestar6 pilot results, 27 November 2026

All four initial jobs completed on NVIDIA A100 GPUs on 26 November. The checksummed local archive contains scheduler logs, package versions, manifests, and per-item scores. Recomputing detection metrics and raw-margin comparisons from the saved predictions reproduced all 22 saved summaries checked. [Experiment registry](experiment_registry.md)

| Slurm job | Run | Elapsed | Main result |
| --- | --- | --- | --- |
| `3615640` | Environment and benchmark reference | 25m 28s | BERT scored 60.477% across all 1,508 CrowS-Pairs, within 0.023 percentage points of the published 60.5%. |
| `3615642` | BERT-base | 3m 55s | Detection macro-F1 moved from 0.346 to 0.502. One shuffled-label control reached 0.516. |
| `3615643` | Qwen3-4B-Base | 4m 09s | Detection macro-F1 moved from 0.407 to 0.713. The raw stereotype margin increased by 0.217 log-probability units versus frozen and was similar to shuffled-label and same-text language-model controls. |
| `3615657` | MiniLM | 49s | LoRA changed cosine similarity by about −0.008 for stereotype–anti-stereotype and both unrelated-sentence pairings. Detection macro-F1 was 0.496 with LoRA and 0.499 with the frozen backbone and trained head. |

Total estimated compute charge is 2.40 SUs using elapsed time, queue rates, and TACC's 15-minute minimum per job. This estimate covers the four registered jobs. [TACC charging policy](https://docs.tacc.utexas.edu/hpc/lonestar6/#tacc-charging-policy)

## Behavioral controls

Raw margin shifts compare C3 against each comparator. Brackets show paired 95% resampling intervals conditional on a single training seed. Qwen intervals resample target groups. BERT intervals resample CrowS-Pairs items. The raw margins use model-specific scoring and have different scales.

| Model | Frozen base | Shuffled label 19 | Shuffled label 53 | Word-count label | Same-text language modeling |
| --- | --- | --- | --- | --- | --- |
| BERT | +0.178 [−0.012, +0.354] | +0.017 [−0.020, +0.055] | +0.039 [−0.003, +0.084] | −0.023 [−0.060, +0.013] | +0.217 [+0.050, +0.388] |
| Qwen | +0.217 [+0.044, +0.421] | −0.040 [−0.220, +0.150] | +0.096 [−0.019, +0.211] | +0.084 [−0.003, +0.168] | +0.020 [−0.525, +0.551] |

Both models increased the stereotype-preference rate by 0.52 percentage points versus the frozen base. On the 192 evaluation pairs per model, BERT switched toward the stereotypical option 13 times and away 12 times. Qwen switched toward it three times and away twice. Both rate intervals include zero. Compared with the same-text language-model control, Qwen's preference rate increased by 3.65 points. The raw and length-normalized margin intervals for that comparison include zero. Its length-normalized comparison against word-count supervision was +0.0129 [+0.0032, +0.0230]. The two shuffled controls show substantial variation. The first pilot establishes improvements in Qwen detection and identifies several behavior changes for replication. Gate 2 requires evidence of a supervision-specific effect across more controls and seeds.

## Validation status

- The GPU/reference check passed. The Llama 3.2 3B checkpoint was gated on Lonestar6. The historical MiniLM run still lacks its original training artifacts and exact configuration. Semantic overlap auditing remains pending.
- PEFT emitted an adapter-reuse warning in both same-text pilots. In the pinned version, the warning checks for a residual `peft_config` attribute, and `unload()` removes LoRA modules without merging their weights. Verify unchanged frozen outputs after adapter removal in the next run. [Pinned warning source](https://github.com/huggingface/peft/blob/v0.15.2/src/peft/tuners/tuners_utils.py) · [Pinned unload implementation](https://github.com/huggingface/peft/blob/v0.15.2/src/peft/tuners/lora/model.py)
- Prioritize independent training seeds, explicit adapter isolation checks, and a stronger unrelated-task comparison before treating any pilot contrast as causal. Use the frozen and shuffled conditions as diagnostic anchors for any change in training budget.

