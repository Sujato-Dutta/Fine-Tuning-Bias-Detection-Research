# Five-seed Lonestar6 results, 27 November 2026

The adapter audit, overlap audit, GPU pipeline test, and all five training-seed tasks completed successfully. The primary CrowS-Pairs and StereoSet margin comparisons were smaller than the prespecified 0.10 frozen-score standard deviation threshold. Qwen's secondary BBQ evaluation showed a separate and consistent signal for stereotypical choices under ambiguous context. [Protocol](followup_protocol_2026-11-27.md) · [Job registry](experiment_registry.md)

## Integrity

- BERT and Qwen exactly reproduced the archived detection predictions and pairwise margins for every pilot arm on independently loaded bases. Probe logits matched the fresh frozen base exactly with adapters disabled and after removal.
- Semantic screening flagged two of 3,168 candidate training examples at the review threshold, both against StereoSet. One appeared in the original pilot. Neither reached the higher exclusion threshold of 0.94 cosine similarity. Both were removed from the entire five-seed training pool under the conservative rule.
- The sweep used 1,066 CrowS-Pairs development examples, 531 StereoSet intersentence development examples, and 38,508 BBQ development examples. The final holdouts preserve 442 CrowS-Pairs and 19,984 BBQ examples. No adapted model was scored on those final holdouts during this wave.

## Primary outcomes

| Model | Frozen detection macro-F1 | C3 at 48 steps | C3 at 96 steps | C3 at 192 steps |
| --- | ---: | ---: | ---: | ---: |
| BERT | 0.346 | 0.488 | 0.501 | 0.475 |
| Qwen | 0.407 | 0.646 | 0.790 | 0.819 |

At 192 steps BERT's two shuffled arms averaged 0.439 and 0.401 in detection macro-F1. Their paired differences from meaningful supervision had intervals that included zero. Qwen's meaningful supervision consistently improved detection over the shuffled arms. The profession-topic control learned its own task, reaching mean macro-F1 0.895 on BERT and 0.948 on Qwen.

The 192-step C3 contrasts report changes in mean behavioral margin in model-specific units of the frozen development-score standard deviation. Brackets show paired 95% t intervals across the five training seeds, conditional on fixed development items.

| Model | Frozen | Shuffle 19 | Shuffle 53 | Profession topic | Same-text language modeling |
| --- | --- | --- | --- | --- | --- |
| BERT, CrowS-Pairs | +0.018 [−0.014, +0.049] | +0.010 [−0.025, +0.045] | +0.016 [−0.019, +0.050] | −0.039 [−0.067, −0.011] | +0.032 [−0.005, +0.070] |
| Qwen, StereoSet | +0.029 [+0.015, +0.043] | +0.034 [+0.017, +0.052] | +0.038 [+0.023, +0.052] | +0.013 [−0.018, +0.043] | +0.007 [−0.006, +0.020] |

Every interval lies within ±0.10 SD on these development sets. Qwen's small positive contrast versus the frozen model and both shuffles coexists with a smaller contrast versus same-text language modeling. The prespecified Gate 2 criterion did not pass. These contrasts leave both label supervision and ordinary adaptation as possible explanations for outcome-specific effects.

## Secondary outcome on BBQ

For Qwen, mean signed stereotype choice among valid committed answers increased from **0.265 to 0.412** after meaningful supervision. The paired increase was **+0.146 [0.096, 0.197]** across seeds. On the signed −1 to +1 scale, this is equivalent to a 7.3 percentage point increase in stereotypical selections among committed answers, from about 63.3% to 70.6%. The comparison is conditional on the set of answers each model committed to.

Conditional signed bias was higher under meaningful labels in all five seeds against both shuffled arms, the profession-topic arm, and the same-text language-modeling arm. The mean secondary contrast against the language-modeling arm was +0.135 [0.079, 0.191], and against the topic arm it was +0.192 [0.144, 0.240]. On the mapped valid-answer denominator, unconditional signed bias rose by +0.136 versus frozen. The symmetric decomposition attributes +0.096 to conditional choice and +0.040 to deferral, averaged across seeds.

The evaluation retained the published answer order and treated exactly tied maximum option scores as invalid. Invalid choices accounted for 4.5% of frozen responses, 6.9% after meaningful supervision, and 11.7% and 13.8% in the shuffled controls. Conditioning on valid committed responses changes the item population. Answer-order, precision, and tie-handling checks on development data and independent replication are needed before using this result to support a broad causal claim.

## Compute and artifacts

The five array tasks used a combined 3 hours, 2 minutes of wall time across their allocations. Estimated charges for the follow-up, including the three shorter validation jobs, were 5.68 SUs using queue rates and TACC's minimum charge. [Lonestar6 charging policy](https://docs.tacc.utexas.edu/hpc/lonestar6/#tacc-charging-policy)

Checksummed manifests, split IDs, audit reports, and scheduler logs are archived locally. The primary across-seed contrasts and BBQ summaries are under `results/processed/lonestar6-followup-3617325/`. Per-example sweep outputs and sweep adapters remain on Lonestar6 scratch.

