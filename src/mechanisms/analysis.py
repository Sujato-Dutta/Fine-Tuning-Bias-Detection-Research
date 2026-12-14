import torch

from src.mechanisms.geometry import factor_cosine, first_order_margin, gradient_factors
from src.mechanisms.patching import activation_gradients, capture_activations, exact_patch


def checkpoint_effects(reference, adapted, margin_forward, adapter_factors, token_mask, *, exact_modules=()):
    """Compare predicted and measured effects on the same tokenized evaluation prompts."""
    modules = tuple(adapter_factors)
    if not modules or not set(exact_modules) <= set(modules):
        raise ValueError("Exact patches must target selected adapted linear modules.")
    adapted_margins, donor = capture_activations(adapted, margin_forward, exact_modules)
    frozen_margins, records, inputs = activation_gradients(reference, margin_forward, modules, include_inputs=True)
    first_order = {}
    for name, (a_factor, b_factor, scale) in adapter_factors.items():
        first_order[name] = first_order_margin(a_factor, b_factor, inputs[name], records[name][1], scale, token_mask)
    exact_deltas = {}
    attribution = {}
    for name in exact_modules:
        recipient, gradient = records[name]
        if recipient.shape != donor[name].shape or recipient.shape[:-1] != token_mask.shape:
            raise ValueError("Exact patches require matched token positions.")
        difference = (donor[name].to(recipient) - recipient).masked_fill(~token_mask.bool()[..., None], 0)
        attribution[name] = (difference.float() * gradient.float()).sum(dim=(1, 2))
        exact_deltas[name] = exact_patch(reference, margin_forward, {name: donor[name]}, {name: token_mask}) - frozen_margins
    prediction = torch.stack(tuple(first_order.values())).sum(0)
    observed = adapted_margins.to(frozen_margins) - frozen_margins
    return {"observed": observed, "predicted": prediction, "remainder": observed - prediction,
            "first_order_modules": first_order, "attribution": attribution, "exact_patches": exact_deltas}


def alignment_at_checkpoint(model, behavior_forward, detection_loss_forward, modules, *, optimizer_deltas=None):
    """Report loss-gradient and realized-step alignments separately at matched modules."""
    names = tuple(modules)
    _, behavior, behavior_inputs = activation_gradients(model, behavior_forward, names, include_inputs=True)
    _, detection, detection_inputs = activation_gradients(model, detection_loss_forward, names, include_inputs=True)
    output = {}
    for name in names:
        b_b, b_a = gradient_factors(behavior_inputs[name], behavior[name][1])
        d_b, d_a = gradient_factors(detection_inputs[name], detection[name][1])
        values = {"detection_loss_gradient_cosine": factor_cosine(d_b, d_a, b_b, b_a)}
        if optimizer_deltas is not None:
            delta_b, delta_a = optimizer_deltas[name]
            values["realized_update_cosine"] = factor_cosine(delta_b, delta_a, b_b, b_a)
        output[name] = values
    return output

