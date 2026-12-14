import torch
from torch import nn
from torch.nn.utils import parametrize


def null_project(b_factor, basis):
    """Project LoRA B's columns out of an orthonormal output subspace."""
    if b_factor.ndim != 2 or basis.ndim != 2 or basis.shape[0] != b_factor.shape[0]:
        raise ValueError("The basis must span the LoRA B output dimension.")
    weight = b_factor.float()
    directions = basis.to(device=weight.device, dtype=weight.dtype)
    return (weight - directions @ (directions.T @ weight)).to(b_factor.dtype)


class OutputNullSpace(nn.Module):
    def __init__(self, basis):
        super().__init__()
        if basis.ndim != 2:
            raise ValueError("Output directions must be a column matrix.")
        basis = basis.detach().float().clone()
        identity = torch.eye(basis.shape[1], device=basis.device)
        if not torch.allclose(basis.T @ basis, identity, atol=5e-5, rtol=5e-5):
            raise ValueError("Output subspace columns must be orthonormal.")
        self.register_buffer("basis", basis)

    def forward(self, weight):
        return null_project(weight, self.basis)


def constrain_online(b_layer, basis):
    """Install the constraint before constructing the optimizer."""
    if parametrize.is_parametrized(b_layer, "weight"):
        raise ValueError("The supplied LoRA B layer is already parametrized.")
    projector = OutputNullSpace(basis.to(b_layer.weight.device))
    parametrize.register_parametrization(b_layer, "weight", projector)


def materialize(b_layer):
    """Fold the effective projected B into a standard exportable adapter."""
    parametrize.remove_parametrizations(b_layer, "weight", leave_parametrized=True)

