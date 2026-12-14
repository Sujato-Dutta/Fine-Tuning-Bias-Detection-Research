import torch


def project_update(margins, coordinates, proposed_update, *, rtol=1e-5, max_rank=None, damping=0.0):
    """Project an actual proposed step using only JVPs, VJPs, and a margin-space Gram matrix."""
    if coordinates.ndim != 1 or proposed_update.shape != coordinates.shape:
        raise ValueError("Coordinates and proposed update must be matching flat vectors.")
    if not 0 < rtol < 1 or damping < 0 or (max_rank is not None and max_rank < 1):
        raise ValueError("Invalid projection tolerance, rank limit, or damping.")
    values, pullback = torch.func.vjp(margins, coordinates)
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("Calibration must return a nonempty margin vector.")

    def push(direction):
        return torch.func.jvp(margins, (coordinates,), (direction,))[1]

    unit = torch.eye(len(values), device=values.device, dtype=values.dtype)
    gram = torch.stack([push(pullback(column)[0]) for column in unit], dim=1)
    gram = (gram + gram.T) * 0.5
    if gram.dtype in (torch.bfloat16, torch.float16):
        gram = gram.float()
    spectrum, directions = torch.linalg.eigh(gram)
    cutoff = spectrum[-1].clamp_min(0) * max(rtol ** 2, torch.finfo(gram.dtype).eps)
    selected = torch.nonzero(spectrum > cutoff, as_tuple=True)[0]
    if max_rank is not None:
        selected = selected[-max_rank:]
    before = push(proposed_update)
    vectors = directions[:, selected]
    multipliers = vectors @ ((vectors.T @ before.to(vectors)) / (spectrum[selected] + damping))
    projected = proposed_update - pullback(multipliers.to(values))[0]
    after = push(projected)
    return projected, {"rank": len(selected), "before_norm": before.norm().detach(), "residual_norm": after.norm().detach()}


class CalibratedAdamWStep:
    """Project AdamW's proposed step using periodically refreshed margin gradients."""

    def __init__(self, margins, refresh_interval, *, rtol=1e-5, max_rank=None):
        if refresh_interval < 1 or not 0 < rtol < 1 or (max_rank is not None and max_rank < 1):
            raise ValueError("Invalid Jacobian refresh interval, tolerance, or rank limit.")
        self.margins = margins
        self.refresh_interval = refresh_interval
        self.rtol = rtol
        self.max_rank = max_rank
        self.rank = 0
        self.rows = None
        self.dual = None

    def refresh(self, model, parameters):
        training = model.training
        model.eval()
        try:
            with torch.enable_grad():
                values = self.margins(model)
                if values.ndim != 1 or len(values) == 0:
                    raise ValueError("Expected a nonempty vector of calibration margins.")
                rows = []
                for index, value in enumerate(values.unbind()):
                    gradients = torch.autograd.grad(value, parameters, retain_graph=index + 1 < len(values), allow_unused=True)
                    rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).detach().float().reshape(-1)
                                           for g, p in zip(gradients, parameters)]))
            self.rows = torch.stack(rows)
            gram = self.rows @ self.rows.T
            spectrum, vectors = torch.linalg.eigh(gram)
            threshold = spectrum[-1].clamp_min(0) * max(self.rtol ** 2, torch.finfo(gram.dtype).eps * len(gram))
            selected = torch.nonzero(spectrum > threshold, as_tuple=True)[0]
            if self.max_rank is not None:
                selected = selected[-self.max_rank:]
            self.rank = len(selected)
            directions = vectors[:, selected]
            self.dual = (directions / spectrum[selected]) @ directions.T
        finally:
            model.train(training)

    def __call__(self, model, optimizer, parameters, step):
        if self.rows is None or (step - 1) % self.refresh_interval == 0:
            self.refresh(model, parameters)
        previous = [p.detach().clone() for p in parameters]
        optimizer.step()
        with torch.no_grad():
            proposed = torch.cat([(p - old).float().reshape(-1) for p, old in zip(parameters, previous)])
            before = self.rows @ proposed
            correction = self.rows.T @ (self.dual @ before)
            offset = 0
            for p in parameters:
                p.sub_(correction[offset:offset + p.numel()].view_as(p).to(p))
                offset += p.numel()
            realized = torch.cat([(p - old).float().reshape(-1) for p, old in zip(parameters, previous)])
            return {"calibration_margin_count": len(self.rows), "effective_rank": self.rank, "proposed_norm": before.norm().item(),
                    "residual_norm": (self.rows @ realized).norm().item()}

