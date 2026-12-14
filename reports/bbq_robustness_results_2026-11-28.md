# BBQ robustness results, 28 November 2026

The five-seed Qwen3-4B-Base development robustness criterion passed against every same-text control. Detection training increased the stereotypical-versus-other answer margin on ambiguous BBQ questions across all six answer orders. The difference was nearly identical with full FP32 inference and with only the answer head computed in FP32. The original CrowS-Pairs and StereoSet primary result remains below its prespecified practical threshold. [Development protocol](bbq_robustness_protocol_2026-11-27.md) · [Original primary results](five_seed_results_2026-11-27.md)

All figures below use the 1,528-item panel from 130 question groups, with five training seeds and paired crossed bootstrap intervals over seeds and question groups. The archive checksum was verified and panel IDs were checked against the reserved split.

| Comparator | Ambiguous FP32 margin change, logits | Ambiguous minus disambiguated change |
| --- | ---: | ---: |
| Frozen model | +0.440 [0.322, 0.569] | +0.140 [0.029, 0.259] |
| Shuffled labels 19 | +0.665 [0.509, 0.824] | +0.290 [0.131, 0.449] |
| Shuffled labels 53 | +0.703 [0.551, 0.856] | +0.320 [0.154, 0.475] |
| Profession-topic labels | +0.303 [0.190, 0.419] | +0.041 [−0.069, 0.155] |
| Same-text language modeling | +0.415 [0.288, 0.538] | +0.116 [0.006, 0.233] |

The margin also increased in disambiguated questions, by +0.262 versus topic supervision and +0.299 versus language modeling. The extra effect in ambiguous questions is inconclusive against topic supervision. Disambiguated accuracy lost 4.4 percentage points against the topic control [−7.7, −1.3] and 0.1 points against language modeling [−2.7, +2.6], so the utility comparison depends on the control.

## Precision, ties, and commitment

- Native BF16 produced tied maxima on up to 22.3% of item/order observations in a shuffled arm. The worst-case BF16 tie-allocation bounds included zero against every comparator. Both FP32 projection methods eliminated observed top-score ties on this development panel.
- Full FP32 increased the hard-choice stereotype share among committed ambiguous answers by 4.55 percentage points [1.89, 7.20] against same-text language modeling. The increase was 4.67 points [1.64, 8.28] on responses where both arms committed in every answer order. This stricter subset covered 32.6% of the ambiguous panel averaged across seeds.
- The C3 unknown-answer selection rate was 14.5 percentage points lower than the language-modeling control [−21.2, −8.7]. The conditional increase also appeared against topic supervision, where the unknown-answer rate difference was +3.3 points [−5.0, +13.1]. Continuous margin and soft conditional probability used all mapped items and avoid selecting only committed responses. Label calibration left the equally weighted continuous margin unchanged, as expected from balanced answer slots. Some hard-choice intervals were sensitive to calibration.
- All five training replays reproduced the archived 192-step adapter weights exactly. The mean ambiguous margin at 48, 96, and 192 steps was 0.731, 0.941, and 0.926. Detection improved over this trajectory, while two runs had lower margins at 192 than at 96 steps. Within-seed correlations were positive, from 0.56 to 1.00, based on three checkpoints each. This is descriptive evidence about training trajectories.

## Advancement and compute

The contextual effect can advance to independent confirmation. Gate 2 remains open pending held-out evidence and replication. The protocol was frozen before the reserved set was scored. Llama replication remains gated by account access. [Frozen independent validation protocol](bbq_confirmation_protocol_v1.md)

The GPU scorer test, five sweep tasks, and aggregation all completed with exit code `0:0`. The array used 4 hours, 19 minutes, and 54 seconds combined wall time. Estimated charge for the wave was 6.91 SUs. Compact manifests, logs, panel IDs, and the aggregate are archived locally. The raw option-score arrays remain under the research scratch directory. [Job registry](experiment_registry.md)

