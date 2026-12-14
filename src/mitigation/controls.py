import random

import torch
from torch.nn import functional as F


def depth_targets(model, suffixes, arm, count, seed):
    """Select equally sized groups of Transformer blocks for the depth comparison."""
    depth = model.config.num_hidden_layers
    if not 1 <= count <= depth // 3:
        raise ValueError("Depth controls need enough blocks for three disjoint groups.")
    layers = {
        "early": range(count),
        "middle": range((depth - count) // 2, (depth - count) // 2 + count),
        "late": range(depth - count, depth),
        "random": random.Random(seed).sample(range(depth), count),
    }[arm]
    return [f"model.layers.{index}.self_attn.{target}" for index in sorted(layers) for target in suffixes]


def effective_update_penalty(model, adapter="default"):
    """Sum squared Frobenius norms of the effective LoRA updates."""
    norm = None
    for module in model.modules():
        if not hasattr(module, "lora_A") or adapter not in module.lora_A:
            continue
        a = module.lora_A[adapter].weight.float()
        b = module.lora_B[adapter].weight.float()
        value = ((b.T @ b) * (a @ a.T)).sum() * module.scaling[adapter] ** 2
        norm = value if norm is None else norm + value
    if norm is None:
        raise ValueError("Expected at least one adapted module.")
    return norm


def preservation_kl(student_logits, frozen_logits):
    if student_logits.shape != frozen_logits.shape or student_logits.ndim != 2:
        raise ValueError("Preservation logits must have matching example and outcome axes.")
    return F.kl_div(student_logits.float().log_softmax(-1), frozen_logits.detach().float().log_softmax(-1),
                    log_target=True, reduction="batchmean")


def mitigation_targets(frozen_margin, standard_margin, treated_margin, standard_f1, treated_f1):
    standard_drift = standard_margin - frozen_margin
    treated_drift = treated_margin - frozen_margin
    retention = treated_f1 / standard_f1 if standard_f1 > 0 else None
    reduction = 1 - max(0.0, treated_drift) / standard_drift if standard_drift > 0 else None
    return {"detection_f1_retention": retention, "harmful_drift_reduction": reduction,
            "standard_drift": standard_drift, "treated_drift": treated_drift,
            "passes": retention is not None and reduction is not None and retention >= 0.95 and reduction >= 0.70}
