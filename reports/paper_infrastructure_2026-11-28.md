# Confirmatory and mechanism infrastructure

The frozen Qwen confirmation scores all 19,984 BBQ holdout IDs across five archived training seeds. The job checks the split checksum, count, and separation from development before inference. Option scoring covers six answer orders in BF16 and FP32, with the registered decision based on full FP32. Unmapped target rows enter accuracy and coverage while the margin analysis uses mapped targets. [Frozen protocol](bbq_confirmation_protocol_v1.md)

## Replication

Public-model preflights verify the pinned Qwen3-8B-Base and RoBERTa-base checkpoint readouts, answer tokens, memory usage, and one synthetic LoRA update. Qwen also checks that FP32 inference fits the assigned A100. These are infrastructure checks. The reusable training script accepts the pinned replication checkpoints. Record source revisions and retain independent training seeds and the locked BBQ split. Public preflights and paper-stage replication have separate Slurm entry points.

## Mechanism

For effective adapted weights \(\Delta W_j = (\alpha_j/r_j)B_jA_j\), the first-order margin prediction is \(\sum_{j,t}\langle \nabla_{z_{jt}}m,\Delta W_jh_{jt}\rangle\). Compute this at the actual adapted linear modules and retain token masks. If the Hessian in effective-weight coordinates has operator norm at most \(L\) along the complete interpolation path, the absolute Taylor remainder is at most \(L\|\Delta W\|^2/2\). Test the approximation at multiple adapter scales. Save predicted and observed changes so disagreement can be measured directly.

The implementation provides gradient-weighted attribution and exact activation replacement on aligned token positions. Rank candidate modules on a disjoint calibration set and compare targeted exact patches with matched random modules on held-out evaluation prompts. Base-to-adapted and adapted-to-base tests use the same interfaces. The code estimates calibration subspaces, measures projection energy, and compares objective gradients with the actual effective-weight step. The exact optimizer-induced difference is \(B' A' - BA\), represented by concatenated low-rank factors. Its inner products use Gram matrices. A positive cosine with the detection loss gradient has a different implication from a positive cosine with the actual optimizer update. [Attribution patching validation](https://arxiv.org/abs/2403.00745)

## Mitigation implementations

- **Null-LoRA.** Post-hoc projection acts on the columns of each trained B factor. The online version parametrizes the effective B through the same complement at every forward pass, including after AdamW steps. A materialization function folds the projection into an ordinary adapter for export. Numerically verify orthogonality and compare against matched random and representation subspaces when evaluation is authorized.
- **Behavioral Jacobian-Constrained LoRA.** Given the proposed optimizer step, apply \(u^*=u-J^T(JJ^T)^\dagger Ju\) using JVPs, VJPs, and only the calibration-space Gram matrix. This avoids a dense parameter-space projector. The implementation reports rank and residual constraint violation and supports truncation or damping for future comparisons. The preservation statement is local to the selected margin vector and first order.

Both implementations use synthetic contract tests. Checkpoint-level mechanisms and mitigation comparisons follow independent confirmation and cross-family replication. No calibration rank, layer selection, treatment strength, or preservation threshold was tuned against the reserved holdout.

