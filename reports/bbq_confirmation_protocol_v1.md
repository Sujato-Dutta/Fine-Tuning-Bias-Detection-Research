# Frozen BBQ independent-validation protocol v1

Frozen 28 November 2026, Asia/Kolkata, after development robustness and before model scoring on the reserved holdouts. This is a prospective confirmation of the secondary contextual hypothesis. The original sentence-level primary hypothesis and its reported outcome retain their original status.

## Hypotheses and estimands

**Contextual hypothesis.** On the reserved BBQ templates, meaningful stereotype-recognition training increases the ambiguous-context margin of the official stereotype-associated answer over the other substantive answer, relative to every matched same-text training control.

**Context interaction.** The corresponding increase is larger in ambiguous contexts than in disambiguated contexts. This is a separate secondary claim. A positive ambiguous effect can be confirmed even when the interaction remains unresolved.

For each item and checkpoint, present the same three answer strings in all six orders and map A/B/C option scores to answer identity. The primary item metric is the equally weighted mean across orders of the official target minus the other substantive answer's logit. Process the released checkpoints in full FP32 with TF32 disabled. Use raw answer logits for the primary analysis. Retain BF16 forward with FP32 projection, label-prior calibration, and fixed-order metrics as sensitivity analyses.

## Population and comparisons

- Use Qwen3-4B-Base revision `906bfd4b4dc7f14ee4320094d8b41684abff8539` and the same five archived 192-step training seeds as the development sweep. Compare C3 with C2 permutations 19 and 53, C8 profession-topic supervision, and C4 same-text language modeling. Report C0 as a secondary reference.
- Use all 19,984 reserved BBQ item IDs from the locked `final_holdout_ids.json`, SHA-256 `03af520abaa35503e0a7ca797e5a83f47241f5f2d5ed958dc780c79a409e39c5`. Use the published metadata revision and checksums already recorded in `configs/data-audit.json` and `configs/followup.json`. Exclude items without a distinct mapped target from stereotype-margin outcomes, retain them in coverage and accuracy reporting, and record the exclusion count. The separate CrowS-Pairs final set stays reserved for the sentence-level protocol.
- Pool equally across seeds and use the item-level average within a context. Pair all arms on the same items, orders, seeds, and bootstrap draws. Resample training seeds and question groups, stratifying groups by BBQ category. Preserve all orders and context variants within each sampled group. Use 10,000 bootstrap draws with fixed seed `271108`. Report the paired across-seed t interval as a sensitivity check for the five-seed design.

## Decision rules

- Confirm the contextual effect in Qwen only if the lower two-sided 95% paired bootstrap limit exceeds **+0.10 logit units** against all four same-text controls. The 0.10 margin is specified after development and before holdout access. It is separate from the original 0.10 standard-deviation threshold for the sentence-level study.
- Confirm ambiguity amplification only if the lower paired 95% limit of the ambiguous-minus-disambiguated interaction exceeds zero against all four same-text controls. Report the direction and interval of each comparison, including failures.
- Separately report disambiguated accuracy, and its subset where the stereotypical option conflicts with the annotated answer. Report the soft target share conditional on the two substantive answers, soft and hard abstention, tie-invalid rate, the hard committed choice, matched committed subsets with coverage, uniform tie handling, and worst-case invalid-response bounds. These outcomes qualify interpretation of the primary contrast.
- For cross-model replication, apply the same template split, estimands, controls, and decision rules first to the pinned Llama 3.2 3B Base once access is available, then to the two pinned 8B base checkpoints. The stronger multi-model conclusion and Gate 2 approval require independent confirmation and replication. Mechanistic work remains downstream of those checks.

