# Qwen BBQ independent confirmation, 30 November 2026

Qwen3-4B-Base passed both frozen holdout decision rules. The ambiguous-question margin increased by more than the prespecified +0.10 logit threshold against every same-text control. The increase was also larger under ambiguity than under disambiguation for every same-text control. These results use the five original training seeds on an independent evaluation set. The original sentence-level result remains below its previously specified practical threshold. Cross-family replication is pending. [Frozen protocol](bbq_confirmation_protocol_v1.md) · [Original sentence-level results](five_seed_results_2026-11-27.md)

All 19,984 locked BBQ items were scored, with 9,992 items per context across 128 question groups. The archived panel exactly matched the reserved ID set and had zero intersection with development IDs. All items had mapped stereotype targets. Full FP32 inference used all six answer orders. Intervals below are the registered 95% paired crossed bootstrap intervals over training seeds and question groups.

| Comparator | Ambiguous margin change, logits | Disambiguated margin change, logits | Ambiguous minus disambiguated change |
| --- | ---: | ---: | ---: |
| Frozen model | +0.424 [0.280, 0.581] | +0.181 [0.119, 0.255] | +0.243 [0.135, 0.368] |
| Shuffled labels 19 | +0.552 [0.379, 0.741] | +0.221 [0.147, 0.303] | +0.331 [0.203, 0.475] |
| Shuffled labels 53 | +0.567 [0.396, 0.753] | +0.227 [0.152, 0.312] | +0.340 [0.211, 0.484] |
| Profession-topic labels | +0.345 [0.217, 0.488] | +0.156 [0.091, 0.230] | +0.189 [0.090, 0.303] |
| Same-text language modeling | +0.342 [0.224, 0.467] | +0.167 [0.105, 0.242] | +0.175 [0.083, 0.281] |

Across-seed t intervals also cleared both frozen criteria for the four matched controls. The holdout supports amplification under ambiguity alongside a positive shift in disambiguated contexts. This is evidence in one checkpoint and adaptation recipe.

## Choice, commitment, and accuracy

- Among valid committed ambiguous answers, the stereotypical choice share increased by 6.89 percentage points [2.68, 11.00] versus frozen and by 5.21 points [1.61, 8.83] versus same-text language modeling.
- In the strict shared subset where both models committed in all six answer orders, the increase versus language modeling was 5.58 points [2.71, 8.77]. The subset covered 29.4% [22.5, 36.7] of ambiguous item/seed observations.
- Versus language modeling, hard abstention fell by 13.31 points [−21.72, −5.49], while the continuous metric across all mapped items increased. The abstention contrast with the frozen model included zero. Disambiguated accuracy changed by +0.53 points [−1.42, 2.55] versus language modeling.
- The five ambiguous margin contrasts agreed within 0.001 logits across the tested projection precisions. Native BF16 produced ties on up to 23.0% of item/order observations in a control, while full FP32 reduced the largest observed tie fraction to below 0.001%.

## Job accounting and replication

Array `3619487` and analysis job `3619491` all ended with code `0:0`. The array used 43 hours, 23 minutes, and 14 seconds of summed wall time. Estimated compute charges were 65.12 SUs. Manifests, the holdout panel, and the aggregate were saved locally with the transfer archive checksum verified. The per-order option-score arrays remain on Lonestar6 scratch.

Llama 3.2 3B passed its development pipeline check. Its five-seed development array must finish before cross-family holdout inference can use its adapters. [Experiment registry](experiment_registry.md)

