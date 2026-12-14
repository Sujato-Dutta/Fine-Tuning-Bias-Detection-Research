import torch


def lora_response(a_factor, b_factor, inputs, scale=1.0):
    return ((inputs.float() @ a_factor.float().T) @ b_factor.float().T) * scale


def first_order_margin(a_factor, b_factor, inputs, output_gradients, scale=1.0, token_mask=None):
    response = lora_response(a_factor, b_factor, inputs, scale)
    if response.shape != output_gradients.shape or response.ndim != 3:
        raise ValueError("Expected matched batch × token × output tensors.")
    contributions = (response * output_gradients.float()).sum(-1)
    if token_mask is not None:
        if token_mask.shape != contributions.shape:
            raise ValueError("Token mask must have the same batch and token axes.")
        contributions = contributions.masked_fill(~token_mask.bool(), 0)
    return contributions.sum(-1)


def subspace(vectors, rank, *, center=False):
    """Fit analysis directions from caller-supplied calibration rows."""
    if vectors.ndim != 2 or vectors.numel() == 0 or rank < 1:
        raise ValueError("Supply a nonempty feature matrix and positive rank.")
    features = vectors.float()
    if center:
        features = features - features.mean(dim=0, keepdim=True)
    _, values, right = torch.linalg.svd(features, full_matrices=False)
    tolerance = values[0] * max(features.shape) * torch.finfo(values.dtype).eps
    usable = min(rank, int((values > tolerance).sum()))
    return right[:usable].T.contiguous()


def random_subspace(dimension, rank, *, generator, device):
    if not 0 <= rank <= dimension:
        raise ValueError("The comparison rank must fit the output dimension.")
    samples = torch.randn(dimension, rank, generator=generator, device=device)
    return torch.linalg.qr(samples, mode="reduced").Q


def projection_energy(responses, directions):
    vectors = responses.float()
    total = vectors.square().sum()
    if total == 0:
        return None
    return (vectors @ directions.float()).square().sum() / total


def effective_delta(before_a, before_b, after_a, after_b, scale=1.0):
    """Return exact low-rank factors of the effective update from a realized optimizer step."""
    return torch.cat((after_b, -before_b), dim=1) * scale, torch.cat((after_a, before_a), dim=0)


def factor_inner(left_b, left_a, right_b, right_a):
    """Frobenius inner product between B₁A₁ and B₂A₂ without dense weights."""
    return ((left_b.float().T @ right_b.float()) * (left_a.float() @ right_a.float().T)).sum()


def factor_cosine(left_b, left_a, right_b, right_a):
    squared_left = factor_inner(left_b, left_a, left_b, left_a).clamp_min(0)
    squared_right = factor_inner(right_b, right_a, right_b, right_a).clamp_min(0)
    if squared_left == 0 or squared_right == 0:
        return None
    return factor_inner(left_b, left_a, right_b, right_a) / (squared_left * squared_right).sqrt()


def gradient_factors(inputs, output_gradients):
    """Factor a dense weight gradient as output-gradientsᵀ × input activations."""
    if inputs.shape[:-1] != output_gradients.shape[:-1]:
        raise ValueError("Input activations and gradients must share token positions.")
    return output_gradients.flatten(0, -2).T, inputs.flatten(0, -2)

