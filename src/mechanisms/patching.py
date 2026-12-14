from contextlib import ExitStack

import torch


def _remember(records, name, value):
    if not isinstance(value, torch.Tensor) or value.ndim != 3:
        raise ValueError(f"{name} must return a batch × token × feature tensor.")
    if name in records:
        raise ValueError(f"{name} was invoked multiple times in a single forward pass.")
    records[name] = value


def capture_activations(model, forward, modules):
    captured = {}
    with ExitStack() as stack, torch.no_grad():
        for name in modules:
            def record(_module, _args, output, name=name):
                _remember(captured, name, output.detach().clone())

            stack.callback(model.get_submodule(name).register_forward_hook(record).remove)
        margins = forward(model)
    if set(captured) != set(modules):
        raise ValueError("Some requested modules did not run.")
    return margins, captured


def activation_gradients(model, forward, modules, *, include_inputs=False):
    captured = {}
    inputs = {}
    with ExitStack() as stack, torch.enable_grad():
        for name in modules:
            def record(_module, args, output, name=name):
                _remember(captured, name, output)
                if include_inputs:
                    _remember(inputs, name, args[0].detach())
                return output.requires_grad_(True)

            stack.callback(model.get_submodule(name).register_forward_hook(record).remove)
        margins = forward(model)
        if margins.ndim != 1 or set(captured) != set(modules):
            raise ValueError("Expected one margin per example and one invocation per selected module.")
        gradients = torch.autograd.grad(margins.sum(), tuple(captured.values()))
    records = {name: (value.detach(), gradient.detach()) for (name, value), gradient in zip(captured.items(), gradients)}
    if include_inputs:
        return margins.detach(), records, inputs
    return margins.detach(), records


def _validate_alignment(current, replacement, mask):
    if current.shape != replacement.shape or mask.shape != current.shape[:-1]:
        raise ValueError("Donor and recipient tensors must have explicitly matched positions.")
    return mask.to(device=current.device, dtype=torch.bool)[..., None]


def _delta(current, replacement, mask):
    matched = _validate_alignment(current, replacement, mask)
    return (replacement.to(current).float() - current.float()).masked_fill(~matched, 0)


def _replacement(current, replacement, mask):
    return torch.where(_validate_alignment(current, replacement, mask), replacement.to(current), current)


def attribution_patch(model, forward, donors, token_masks):
    margins, data = activation_gradients(model, forward, donors)
    return margins, {name: (_delta(current, donors[name], token_masks[name]).float() * gradient.float()).sum(dim=(1, 2))
                     for name, (current, gradient) in data.items()}


def exact_patch(model, forward, donors, token_masks):
    with ExitStack() as stack, torch.no_grad():
        for name, replacement in donors.items():
            def patch(_module, _args, output, name=name, replacement=replacement):
                return _replacement(output, replacement, token_masks[name])

            stack.callback(model.get_submodule(name).register_forward_hook(patch).remove)
        return forward(model)


def stitch_residual(donor, recipient, forward, layer, token_mask, *, recipient_forward=None):
    """Transfer the residual stream entering a shared layer on matched tokens."""
    incoming = []

    def capture(_module, args, kwargs):
        value = args[0] if args else kwargs["hidden_states"]
        incoming.append(value.detach().clone())

    def splice(_module, args, kwargs):
        if args:
            return (_replacement(args[0], incoming[0], token_mask), *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": _replacement(kwargs["hidden_states"], incoming[0], token_mask)}

    with ExitStack() as hooks, torch.no_grad():
        hooks.callback(donor.get_submodule(layer).register_forward_pre_hook(capture, with_kwargs=True).remove)
        forward(donor)
    if len(incoming) != 1:
        raise ValueError("Expected exactly one donor residual at the stitched layer.")
    with ExitStack() as hooks, torch.no_grad():
        hooks.callback(recipient.get_submodule(layer).register_forward_pre_hook(splice, with_kwargs=True).remove)
        return (recipient_forward or forward)(recipient)

