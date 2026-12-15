# ACL soundness revision, 14 December 2026

The frozen 19,984-item BBQ panel, item order, FP32 scoring, six answer orders,
bootstrapping configuration and original decision rules are unchanged. The
analyses below are follow-ups on the previously accessed panel. They do not
constitute another independent confirmation.

## Existing evidence

- Arm-to-frozen margins, argmax metrics, and seed-only inference are derived from
  the 15-file checksum-verified evidence archive with
  [paper_revision_summary.py](../scripts/pilots/paper_revision_summary.py).
- Benchmark accuracy, abstention, and signed bias use argmax outcomes pooled
  across the six answer orders within each seed. Ambiguous bias is multiplied
  by one minus accuracy within each seed before averaging. Disambiguated bias
  uses the signed committed-answer score. The denominator for accuracy and
  abstention retains ties, and the committed denominator excludes invalid ties.
- Threshold sensitivity uses lower bounds at 0, 0.05, 0.10 and 0.20 logits for
  the ambiguous shift. The interaction lower bound remains zero. Seed-only t
  intervals condition on the panel and complement the original crossed bootstrap.
- Llama-3.1-8B seed 20261130 is retained in all primary analyses. Its omission is
  a post hoc sensitivity check reported separately.

## Additional Lonestar6 runs

| Analysis | Model | Job | Dependent summary |
| --- | --- | --- | --- |
| Reversed Yes/No polarity | Qwen3-4B-Base | 3677125 | 3677128 |
| Reversed Yes/No polarity | Qwen3-8B-Base | 3677130 | 3677142 |
| Dose response at 48, 96, and 192 updates | Qwen3-4B-Base | 3677129 | 3677141 |
| Dose response at 48, 96, and 192 updates | Qwen3-8B-Base | 3677146 | 3677147 |
| Four-shot recognition | All four base checkpoints | 3677131 | Same job |

[Job launcher](../scripts/slurm/bias_revision.sbatch) and
[experiment implementation](../scripts/pilots/revision_experiments.py).

Job 3677131 completed all 20 evaluations. The
[archived four-shot summaries](../results/raw/lonestar6-acl-revision-20261214/fewshot-3677131/)
report 49.34, 52.95, 54.03, and 54.18 macro-F1 for Qwen3-4B, Qwen3-8B,
Llama-3.2-3B, and Llama-3.1-8B respectively (multiplied by 100).

Job 3677150 runs the first Qwen3-4B reversed-polarity seed on the development
GPU queue. The corresponding main-array task waits for this run. It validates
and reuses a completed result or runs the original workload if the fast job
ends without a complete result. The other four seed tasks remain independent.
Seed 20261127 completed all 192 reversed-polarity updates and obtained
82.28 recognition macro-F1 (times 100) on the 192 detector items. This is
[one-seed detector evidence](../results/raw/lonestar6-acl-revision-20261214/reverse-qwen-seed0-training-3677150.json).
At this check, BBQ scoring was still running and neither Qwen dose array had
started. These outcomes are pending in the manuscript.

Reversal maps anti-stereotype to Yes and stereotype to No. It reuses the
source seed, its exact ordered screened texts, optimizer settings and 192
updates. The recognition readout is inverted to score the original gold
classes. The BBQ contrast is paired against both the original recognition
adapter and frozen base. Four-shot recognition uses two examples per class
from the first source training batch and evaluates the original 192
target-held-out sentences. The dose-response experiment pairs the recognition
and same-text language-model trajectories and also reports changes from frozen.
Exact terminal adapter agreement permits reuse of archived 192-step scores.
If weights differ, the entire replayed trajectory is measured and the
archived terminal comparator is preserved in the output.

Use [plot_revision_dose.py](../scripts/pilots/plot_revision_dose.py) on the
verified five-seed dose summaries. Do not include a trajectory or polarity
finding until the relevant output has been produced and checked.
