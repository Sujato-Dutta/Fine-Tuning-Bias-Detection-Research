# BBQ contextual-effect robustness protocol

Recorded 27 November 2026 before the robustness results. The five-seed CrowS-Pairs and StereoSet margin comparisons remain the original primary test, which did not meet its 0.10 SD threshold. BBQ is an exploratory secondary finding with a separate validation path. The reserved 19,984 BBQ and 442 CrowS-Pairs items stay outside these runs.

## Development robustness

- Select a fixed panel using development IDs and template metadata alone, with up to 12 question groups per category and six items per context per group. The realized panel contains 1,528 items from 130 groups across all 11 categories, with 764 ambiguous and 764 disambiguated items. Each of the five existing training seeds uses the same panel. Compare the full set of archived Qwen3-4B-Base arms, including the frozen model, both shuffled-label controls, the topic control, and the same-text language-modeling control.
- Score all six permutations of the three published answer strings. Map letter-token scores back to their semantic answer before aggregation. Compare native BF16, BF16 hidden states with an FP32 answer projection, and FP32 forward and projection with TF32 disabled. The FP32 check computes with the released checkpoint values. Use the same tokenization and prompts for all precision conditions.
- Analyze raw scores and scores with content-free option priors removed in letter space before restoring answer identity. Estimate the prior from three fixed filler prompts for each arm and precision. A fixed additive label prior cancels from an equally weighted linear margin across all six permutations. Calibration can still change discrete choices, ties, nonlinear probabilities, and individual-order contrasts. [Contextual calibration](https://proceedings.mlr.press/v139/zhao21c.html)
- Use the target-versus-other option logit margin as the continuous statistic and report the soft probability conditional on the two committed choices. Separately track unknown-answer probability, hard abstention, validity, and disambiguated accuracy. Report the complete available-item margin, tie exclusion, uniform choice among tied maxima, and the shared item/order subset where both arms have unique committed choices. Report common-subset coverage. Bound the conditional-choice difference by assigning tied responses to worst-case opposing choices in each arm. Also report the disambiguated subset where the stereotypic option conflicts with the annotated correct answer.
- Use a paired crossed bootstrap resampling training seeds and BBQ question groups within category. Pair all controls and contexts on the same draws. Keep all six orders and both contexts in their question-group sampling unit. Average each seed's estimated ratio equally. Early and late training associations use the 48, 96, and 192 step detection checkpoints and matched replayed BBQ margins, with final adapter equality reported separately. Treat the association as descriptive because both outcomes may change with training duration.

## Progression criterion

Advance the contextual hypothesis only if the equally weighted FP32 ambiguous margin is positive against all same-text controls, with the lower paired 95% bootstrap limit above zero, and the direction agrees with BF16 plus an FP32 head. Check the ambiguous-minus-disambiguated interaction, common-commit coverage and worst-case bounds separately. If a contrast depends on answer order, hard ties, subset selection, or contextual calibration, narrow the claim to the validated outcome and setting. The criterion is for development progression. It does not change the original test's outcome or constitute independent confirmation.

## Candidate independent test

If development robustness passes, freeze a versioned hypothesis, model/cohort, answer-order and precision specification, primary ambiguous continuous contrast, context interaction, comparator list, minimum effect, and bootstrap before enabling final-holdout inference. Use BBQ's reserved template-held-out set and lock the analysis before seeing its scores. Maintain the separately reported sentence-level outcome and the original primary result. Replicate first on Llama 3.2 3B Base, then scale to the two 8B base checkpoints. [BBQ](https://aclanthology.org/2022.findings-acl.165/)

| Replication checkpoint | Pinned revision | Access |
| --- | --- | --- |
| `meta-llama/Llama-3.2-3B` | `13afe5124825b4f3751f836b40dafda64c1ed062` | Gated, approved account token required |
| `Qwen/Qwen3-8B-Base` | `49e3418fbbbca6ecbdf9608b4d22e5a407081db4` | Public |
| `meta-llama/Llama-3.1-8B` | `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` | Gated, approved account token required |

