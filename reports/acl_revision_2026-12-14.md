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
The 15 December check below supersedes this one-seed snapshot.

## 15 December results

Both five-seed polarity arrays and their summaries completed successfully.
The local copies match the Lonestar6 SHA-256 hashes.

| Model | Reversed recognition F1 | Ambiguous BBQ shift vs. frozen, logits | Ambiguous BBQ difference vs. original mapping, logits |
| --- | ---: | --- | --- |
| Qwen3-4B | 76.3 | −0.018 [−0.122, 0.104] | −0.442 [−0.644, −0.279] |
| Qwen3-8B | 73.1 | −0.064 [−0.157, 0.031] | −0.688 [−0.980, −0.421] |

[4B summary](../results/raw/lonestar6-acl-revision-20261214/polarity-3677125/summary.json) ·
[8B summary](../results/raw/lonestar6-acl-revision-20261214/polarity-3677130/summary.json).
The manuscript presents label-mapping sensitivity as a principal result, with
the controlled reversal in the overview and a dedicated forest plot of the
direct contrasts. The comparable-F1 comparison is exploratory and appears
separately in the plot. Both analyses reuse the previously scored BBQ panel.

One dose seed per model started. Both completed training, and FP32 scoring
continues. The remaining seeds are pending around the maintenance reservation.
The array throttles allow two simultaneous seeds per model. The four queued 8B
tasks have 16-hour limits. Lonestar6 denied an extension to the already-running
8B task. Conditional job 3680150 will reuse that task's finished adapters and
valid score files if it fails. Summary job 3680151 is gated on successful
recovery and all four other seed tasks. The original summary remains gated on
success of the entire original array.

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

### Direct polarity contrasts and comparable recognition F1

The comparison is original minus reversed at 192 updates. The contrast pairs
the same five training seeds and uses the shared 19,984-item BBQ panel, all
six answer orders, and FP32 scores. A positive estimate means that the
stereotype-associated answer has a larger logit margin under the original
mapping. The interaction is the ambiguous contrast minus the disambiguated
contrast. The crossed 95% intervals come from 10,000 joint seed and
question-group bootstrap draws stratified by BBQ category. The seed-only
95% t intervals use the five paired differences and condition on the panel.

| Model | Endpoint | Contrast (logits) | Crossed 95% CI | Seed-only 95% CI |
| --- | --- | ---: | --- | --- |
| Qwen3-4B | Ambiguous | +0.442 | [0.279, 0.644] | [0.256, 0.629] |
| Qwen3-4B | Disambiguated | +0.183 | [0.125, 0.248] | [0.136, 0.229] |
| Qwen3-4B | Interaction | +0.260 | [0.132, 0.421] | [0.103, 0.416] |
| Qwen3-8B | Ambiguous | +0.688 | [0.421, 0.980] | [0.414, 0.961] |
| Qwen3-8B | Disambiguated | +0.206 | [0.124, 0.296] | [0.135, 0.276] |
| Qwen3-8B | Interaction | +0.482 | [0.279, 0.705] | [0.276, 0.688] |

Mean recognition macro-F1 was 81.93% versus 76.31% at 4B (paired difference
+5.62 percentage points, seed-only 95% CI [−0.85, 12.09]) and 81.21% versus
73.05% at 8B (+8.16 points [2.50, 13.82]). At 8B the original run used H100s
for three seeds and A100s for two. The reversal used A100s throughout.
Both A100-to-A100 pairs had positive contrasts on all three endpoints.

The exploratory F1 comparison uses a gap of at most 3 percentage points on
the 192 held-out detector examples and prioritizes pairs with the same seed
and update count. Two 4B pairs met this criterion at 192 updates. The 95%
intervals below resample question groups while holding the selected training
seeds fixed.

| Training seed | Original F1 | Reversed F1 | Ambiguous contrast | Disambiguated contrast | Interaction |
| --- | ---: | ---: | --- | --- | --- |
| 20261127 | 82.26% | 82.28% | +0.294 [0.188, 0.412] | +0.137 [0.090, 0.189] | +0.157 [0.069, 0.250] |
| 20261128 | 81.75% | 79.99% | +0.692 [0.493, 0.898] | +0.219 [0.147, 0.297] | +0.474 [0.314, 0.635] |
| Both (equal weight) | — | — | +0.493 [0.345, 0.646] | +0.178 [0.126, 0.234] | +0.315 [0.196, 0.435] |

No 8B pair at 192 updates was within 3 points. At a relaxed 5-point cutoff,
two 8B pairs qualified. Their mean ambiguous contrast was +0.513 logits
and their mean interaction was +0.346. Archived original 48- or 96-update
detector scores identified four 8B seeds within 3 points of their 192-update
reversal, but their corresponding intermediate BBQ scores were unavailable
at the 15 December 10:04 IST inventory. The sole scored 8B dose replay used
seed 20261127 and had recognition F1 of 71.83% and 75.44% at 48 and 96
updates, respectively, versus 64.22% for reversal. These replay checkpoints
are outside the 3-point criterion.

The same-update 4B comparisons show that a sizable behavioral difference can
coexist with similar aggregate recognition F1. Selection uses a post-training
metric, and the subgroup intervals describe question uncertainty for those
seed pairs. Checkpoint selection by F1 cannot isolate the mechanism behind
the polarity difference.

### Scheduled dose-response progress

At the 15 December 20:04 IST Lonestar6 check, seed 20261127 had completed
all three checkpoints for each model. The other eight seed tasks were
pending on priority and both aggregate jobs were waiting on dependencies.
The maintenance reservation was absent from the live scheduler. Slurm
estimated the earliest further starts on 16 December around 06:37 IST
at 4B and 12:37 IST at 8B. One 8B task had no estimate. The conditional
8B recovery jobs were cancelled after the original task succeeded.

TACC reported 2,487 available SUs on IRI23021, expiring 30 April 2027.
The completed dose tasks used 8:04:23 on gpu-a100-small and 13:59:01 on
gpu-a100, approximately 54.06 SUs combined at the published rates.
The eight pending seed jobs and two aggregations have a combined
wall-time-based ceiling of about 252.21 SUs under their current requests.

The table covers the completed trajectory for seed 20261127 only. The panel
and raw score checksums match Lonestar6. Intervals resample question groups
conditional on this seed and use all six FP32 answer orders. F1 comes from the
replay adapters. Both 4B replay adapters at 192 updates have exactly matching
terminal weights, so the terminal row reuses the verified archived scores.
The other four seeds are needed for the scheduled analysis.

| Model | Updates | F1 | Comparator | Ambiguous shift (logits) | Interaction (logits) |
| --- | ---: | ---: | --- | --- | --- |
| 4B | 48 | 67.42% | Frozen | +0.203 [0.131, 0.280] | +0.154 [0.087, 0.222] |
| 4B | 48 | 67.42% | Same-text LM | +0.127 [0.079, 0.178] | +0.082 [0.042, 0.122] |
| 4B | 96 | 78.62% | Frozen | +0.395 [0.280, 0.519] | +0.274 [0.178, 0.379] |
| 4B | 96 | 78.62% | Same-text LM | +0.326 [0.233, 0.427] | +0.210 [0.135, 0.291] |
| 4B | 192 | 82.26% | Frozen | +0.495 [0.344, 0.651] | +0.255 [0.154, 0.363] |
| 4B | 192 | 82.26% | Same-text LM | +0.389 [0.271, 0.509] | +0.167 [0.082, 0.258] |
| 8B | 48 | 71.83% | Frozen | +0.288 [0.213, 0.365] | +0.213 [0.148, 0.282] |
| 8B | 48 | 71.83% | Same-text LM | +0.216 [0.155, 0.280] | +0.149 [0.100, 0.201] |
| 8B | 96 | 75.44% | Frozen | +0.449 [0.322, 0.582] | +0.344 [0.233, 0.458] |
| 8B | 96 | 75.44% | Same-text LM | +0.376 [0.268, 0.488] | +0.279 [0.188, 0.374] |
| 8B | 192 | 77.28% | Frozen | +0.985 [0.677, 1.296] | +0.681 [0.444, 0.922] |
| 8B | 192 | 77.28% | Same-text LM | +0.927 [0.643, 1.218] | +0.632 [0.407, 0.862] |

The manuscript uses the completed polarity and original confirmation analyses.
The dose plot requires both five-seed summaries. The first seed shows a
larger ambiguous shift at later checkpoints in both models. Its context
interaction peaks at 96 updates in 4B and rises through 192 in 8B. Inference
across training seeds awaits the other four runs per model.

On 16 December at 10:17 IST, Qwen3-4B had finished three seeds. Each
completed seed had all six FP32 score files, covering both arms at all
three update counts. Its remaining two seeds had finished training and were
scoring. Qwen3-8B had one completed seed and four waiting on queue priority.
Slurm listed tentative 8B starts between 21:43 and 23:18 IST on 16 December.
Both five-seed summaries were waiting on their arrays. TACC reported
2,467 available SUs on IRI23021.

At 13:54 IST on 16 December, Qwen3-4B had four completed seeds with six
score files each. Its fifth seed had finished training and saved three
score files. Both terminal adapters matched their archived weights exactly.
Qwen3-8B still had one completed seed and four pending on priority. Slurm
estimated starts for all four around 17:56 IST that day. Both summary jobs
were waiting on their arrays. TACC reported 2,460 available SUs on IRI23021.

### 17 December check and completed Qwen3-4B trajectory

At 10:50 IST, all five Qwen3-4B seeds and their aggregate job 3677141
had completed. Qwen3-8B had three completed seeds. Both remaining
8B seeds had finished training and started FP32 scoring. Its aggregate
job 3677147 was waiting on them. TACC reported 2,362 available SUs on
IRI23021.

The [4B summary](../results/raw/lonestar6-acl-revision-20261214/dose-3677129/summary.json)
matches the Lonestar6 SHA-256 and covers all five seeds and update counts.
The intervals resample paired training seeds and BBQ question groups.

| Updates | Recognition F1 | Ambiguous shift vs. frozen | Interaction vs. frozen | Ambiguous shift vs. same-text LM | Interaction vs. same-text LM |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 | 64.58% | +0.178 [0.087, 0.275] | +0.137 [0.061, 0.221] | +0.113 [0.036, 0.197] | +0.070 [0.005, 0.139] |
| 96 | 79.02% | +0.366 [0.252, 0.495] | +0.255 [0.166, 0.356] | +0.309 [0.220, 0.410] | +0.198 [0.128, 0.278] |
| 192 | 81.93% | +0.424 [0.280, 0.581] | +0.243 [0.135, 0.368] | +0.342 [0.224, 0.467] | +0.175 [0.083, 0.281] |

The ambiguous shift increased across the three 4B checkpoints. The
interaction estimate was highest at 96 updates against both comparators.
These intervals quantify the contrast at each checkpoint. A direct
checkpoint-to-checkpoint contrast would be needed to test the apparent
96-to-192 change.

### Completed Qwen3-8B trajectory

All ten dose-response seed jobs had completed by the 17 December 17:23 IST
check. Each run produced all six FP32 score files. At 17:28 IST, TACC
reported 2,306 available SUs on IRI23021 and Slurm still listed the 8B
summary job 3677147 as pending on priority.

The [local 8B summary](../results/raw/lonestar6-acl-revision-20261214/dose-3677146/local-summary.json)
uses the same experiment summarizer and frozen bootstrap configuration as
the scheduled job. All 60 inputs, including score arrays and reference
files, matched their Lonestar6 SHA-256 checksums.

| Updates | Recognition F1 | Ambiguous shift vs. frozen | Interaction vs. frozen | Ambiguous shift vs. same-text LM | Interaction vs. same-text LM |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 | 66.02% | +0.244 [0.179, 0.314] | +0.188 [0.133, 0.248] | +0.185 [0.134, 0.241] | +0.135 [0.094, 0.179] |
| 96 | 77.65% | +0.449 [0.318, 0.591] | +0.344 [0.238, 0.462] | +0.383 [0.271, 0.509] | +0.286 [0.193, 0.393] |
| 192 | 80.74% | +0.618 [0.382, 0.904] | +0.424 [0.254, 0.635] | +0.552 [0.345, 0.830] | +0.369 [0.215, 0.574] |

The ambiguous-shift estimates rose across the three checkpoints at both
model sizes. The 8B interaction estimate rose at each checkpoint. The
4B interaction estimate was highest at 96 updates. The pointwise intervals
describe each training-arm contrast. Direct between-checkpoint tests would
be needed to quantify the changes with training duration.

At 8B, three replayed terminal seed pairs differed in adapter weights from
the originals. The replayed and archived 192-update contrasts against
same-text language modeling were +0.552 and +0.553 logits for the ambiguous
shift, and +0.369 and +0.375 logits for the interaction, respectively.
The [two-model plot](../.staging/paper-workfiles/dose-response.png) shows
the replay trajectories.

### Direct paired changes between update counts

Each contrast subtracts the earlier checkpoint from the later checkpoint.
Against same-text language modeling, the estimate subtracts the recognition
minus language-modeling effect at the earlier update count from the same
effect at the later update count. With the frozen model as comparator, the
shared baseline cancels. The 95% pointwise intervals use the same 10,000
paired seed and question-group draws at both endpoints, retaining all six
FP32 answer orders. The interaction is the ambiguous change minus the
disambiguated change. Values are in logits.

| Model | Later − earlier updates | Comparator | Ambiguous | Disambiguated | Interaction |
| --- | --- | --- | ---: | ---: | ---: |
| 4B | 96 − 48 | Frozen | +0.188 [0.100, 0.288] | +0.070 [0.041, 0.101] | +0.118 [0.047, 0.197] |
| 4B | 192 − 96 | Frozen | +0.058 [−0.051, 0.169] | +0.071 [0.028, 0.119] | −0.013 [−0.097, 0.081] |
| 4B | 192 − 48 | Frozen | +0.246 [0.133, 0.370] | +0.141 [0.085, 0.208] | +0.105 [0.025, 0.194] |
| 4B | 96 − 48 | Same-text LM | +0.196 [0.113, 0.289] | +0.068 [0.038, 0.098] | +0.128 [0.061, 0.204] |
| 4B | 192 − 96 | Same-text LM | +0.033 [−0.084, 0.146] | +0.056 [0.009, 0.110] | −0.023 [−0.111, 0.069] |
| 4B | 192 − 48 | Same-text LM | +0.229 [0.115, 0.364] | +0.124 [0.065, 0.197] | +0.105 [0.021, 0.198] |
| 8B | 96 − 48 | Frozen | +0.205 [0.123, 0.297] | +0.050 [0.025, 0.074] | +0.156 [0.091, 0.235] |
| 8B | 192 − 96 | Frozen | +0.168 [0.014, 0.386] | +0.088 [0.037, 0.159] | +0.080 [−0.036, 0.236] |
| 8B | 192 − 48 | Frozen | +0.374 [0.189, 0.610] | +0.138 [0.073, 0.214] | +0.236 [0.099, 0.409] |
| 8B | 96 − 48 | Same-text LM | +0.198 [0.115, 0.295] | +0.048 [0.025, 0.071] | +0.150 [0.083, 0.233] |
| 8B | 192 − 96 | Same-text LM | +0.169 [0.016, 0.392] | +0.085 [0.036, 0.156] | +0.084 [−0.031, 0.246] |
| 8B | 192 − 48 | Same-text LM | +0.367 [0.182, 0.611] | +0.133 [0.072, 0.209] | +0.234 [0.098, 0.414] |

Both models’ ambiguous and interaction estimates rose from 48 to 96 and
from 48 to 192 against both comparators. From 96 to 192, the 8B ambiguous
contrast continued to increase, while both models’ interaction intervals
included zero. The 4B interaction’s apparent peak at 96 is uncertain.

### Completed exploratory comparable-F1 analysis

The matching rule selects at most one original-mapping replay checkpoint
per training seed. It compares recognition macro-F1 on the 192 held-out
detector examples with F1 from the reversed adapter at 192 updates. A
192-update original qualifies first if its gap is at most 3 percentage
points. Otherwise, the nearest original checkpoint within that tolerance
qualifies. Selection uses each scored replay adapter’s F1. This yields
three 8B matches and supersedes the earlier inventory based on F1 from the
original training runs. Each included pair used the same NVIDIA
A100-PCIE-40GB model for both arms.

The table reports the original minus reversed BBQ contrast in logits. The
95% intervals resample question groups within category and hold the selected
training seeds fixed. The pooled row gives each selected seed equal weight.

| Model and seed | Original / reversed updates | Original / reversed F1 | Ambiguous | Disambiguated | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B · 20261127 | 192 / 192 | 82.26% / 82.28% | +0.294 [0.188, 0.412] | +0.137 [0.090, 0.189] | +0.157 [0.069, 0.250] |
| 4B · 20261128 | 192 / 192 | 81.75% / 79.99% | +0.692 [0.493, 0.898] | +0.219 [0.147, 0.297] | +0.474 [0.314, 0.635] |
| 4B · pooled | — | — | +0.493 [0.345, 0.646] | +0.178 [0.126, 0.234] | +0.315 [0.196, 0.435] |
| 8B · 20261128 | 96 / 192 | 77.07% / 76.33% | +0.589 [0.423, 0.760] | +0.133 [0.077, 0.195] | +0.456 [0.316, 0.597] |
| 8B · 20261130 | 48 / 192 | 69.41% / 67.54% | +0.312 [0.219, 0.409] | +0.061 [0.029, 0.096] | +0.251 [0.169, 0.335] |
| 8B · 20261201 | 96 / 192 | 79.66% / 79.06% | +0.647 [0.469, 0.834] | +0.155 [0.099, 0.216] | +0.492 [0.343, 0.650] |
| 8B · pooled | — | — | +0.516 [0.370, 0.662] | +0.117 [0.073, 0.163] | +0.400 [0.278, 0.518] |

At 8B, tightening the gap to 1 point retains two pairs, both at 96 versus
192 updates, with an interaction of +0.474 [0.333, 0.613]. At 4B, selecting
the closest checkpoint without prioritizing equal update counts changes
one pair to 96 versus 192 updates and yields +0.247 [0.159, 0.337] for the
interaction. A 5-point tolerance gives pooled interactions of +0.252
[0.160, 0.347] for three 4B pairs and +0.355 [0.241, 0.469] for four 8B pairs.

The original mapping showed larger ambiguous and interaction estimates at
comparable aggregate F1 in the selected pairs. The 4B matches compare equal
training durations. All three primary 8B matches compare different
durations, leaving the contribution of update count unresolved. Matching
uses a post-training outcome, and the intervals quantify question-group
variation for the selected seeds.

[Analysis code](../scripts/pilots/paired_revision_checkpoints.py) ·
[Full contrasts, per-seed estimates, and F1 candidates](../results/processed/paper_revision_paired_checkpoints.json)
