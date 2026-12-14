"""Intervene on effective LoRA singular components selected on disjoint calibration groups."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path

from scripts.pilots.compare_geometry import archive
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import correlation, extract_factors, logits_for_rows, margin, read
from scripts.pilots.qwen_mechanism_wave import development_data, input_batches, wave_splits
from scripts.pilots.run import classifier_logits, detection_examples, detection_predictions, label_ids, make_examples
from src.data.pilot_data import grouped_split, load_locked_data, normalize
from src.evaluation.bbq_robustness import ORDERS, canonical_logits, option_scores, prepare_robustness


def compact_svd(a, b, scale):
    import torch

    left, left_core = torch.linalg.qr(b.float(), mode="reduced")
    right, right_core = torch.linalg.qr(a.float().T, mode="reduced")
    u, s, v = torch.linalg.svd(scale * left_core @ right_core.T, full_matrices=False)
    return left @ u, s, v @ right.T


@contextmanager
def apply_delta(model, directions, coefficient):
    from src.mechanisms.geometry import lora_response

    with ExitStack() as stack:
        for name, (left, energy, right) in directions.items():
            def patch(_layer, args, output, left=left * energy, right=right):
                return output + lora_response(right, left, args[0], coefficient).to(output)

            stack.callback(model.get_submodule(name).register_forward_hook(patch).remove)
        yield


def linear_pass(wrapped, bare, tokenizer, items, rows, options, factors, svds=None, orders=ORDERS):
    import torch
    from src.mechanisms.geometry import first_order_margin
    from src.mechanisms.patching import activation_gradients

    values = defaultdict(lambda: defaultdict(list))
    influence = {name: torch.zeros_like(parts[1]) for name, parts in (svds or {}).items()}
    names = tuple(next(iter(factors.values())))
    for block, aligned, tokens, _ in input_batches(tokenizer, items, [(row, order) for order in orders for row in rows], 4):
        bare.requires_grad_(False)
        with wrapped.disable_adapter():
            _, grads, incoming = activation_gradients(
                bare, lambda model: margin(logits_for_rows(model, tokens, options)[0], aligned), names, include_inputs=True)
        mask = tokens.attention_mask
        if svds is not None:
            for name, (left, energy, right) in svds.items():
                vector_response = (incoming[name].float() @ right.T) * energy
                directional_gradient = grads[name][1].float() @ left
                influence[name] += (vector_response * directional_gradient * mask[..., None]).sum((0, 1))
        else:
            for condition, updates in factors.items():
                result = sum(first_order_margin(*updates[name][:2], incoming[name], grads[name][1], updates[name][2], mask)
                             for name in names)
                for (record, _), value in zip(block, result.tolist()):
                    values[record["id"]][condition].append(value)
        del grads, incoming
    return influence if svds is not None else values


def selected_components(svds, scores, count):
    ranking = sorted(((value, name, index) for name, row in scores.items() for index, value in enumerate(row.tolist())),
                     key=lambda row: (-row[0], row[1], row[2]))[:count]
    return ranking, components_from_ranking(svds, ranking)


def components_from_ranking(svds, ranking):
    selected = defaultdict(list)
    for _, name, index in ranking:
        selected[name].append(index)
    return {name: (svds[name][0][:, indices], svds[name][1][indices], svds[name][2][indices])
            for name, indices in selected.items()}


def random_components(selected, seed):
    import torch
    from src.mechanisms.geometry import random_subspace

    device = next(iter(selected.values()))[0].device
    generator = torch.Generator(device=device).manual_seed(seed)
    return {name: (random_subspace(left.shape[0], energy.numel(), generator=generator, device=device),
                   energy, random_subspace(right.shape[1], energy.numel(), generator=generator, device=device).T)
            for name, (left, energy, right) in selected.items()}


def dominant_components(svds, selected):
    return {name: (svds[name][0][:, :len(spectrum)], spectrum.sort(descending=True).values, svds[name][2][:len(spectrum)])
            for name, (_, spectrum, _) in selected.items()}


def detection_directions(wrapped, bare, tokenizer, token_lists, targets, selected):
    import torch
    from src.mechanisms.patching import activation_gradients

    matrices = {name: left.new_zeros((left.shape[0], right.shape[1])) for name, (left, _, right) in selected.items()}
    bare.requires_grad_(False)
    for start in range(0, len(token_lists), 4):
        tokens = token_lists[start:start + 4]
        labels = torch.tensor(targets[start:start + 4], device="cuda")
        # The classifier uses left padding. Its per-example loss is the original full-vocabulary objective.
        mask = torch.tensor([[0] * (max(map(len, tokens)) - len(row)) + [1] * len(row) for row in tokens],
                            device="cuda", dtype=torch.bool)
        with wrapped.disable_adapter():
            _, grads, inputs = activation_gradients(
                bare, lambda model: torch.nn.functional.cross_entropy(classifier_logits(model, tokenizer, tokens, True),
                                                                      labels, reduction="none"),
                matrices, include_inputs=True)
        for name, matrix in matrices.items():
            matrix.addmm_(grads[name][1][mask].T, inputs[name][mask], alpha=-1)
    result = {}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(271243)
        for name, matrix in matrices.items():
            spectrum = selected[name][1].sort(descending=True).values
            count = len(spectrum)
            if not torch.isfinite(matrix).all() or matrix.norm().item() == 0:
                raise ValueError(f"Detection gradient is invalid for {name}.")
            left, _, right = torch.svd_lowrank(matrix, q=min(min(matrix.shape), count + 8), niter=5)
            result[name] = (left[:, :count], spectrum, right[:, :count].T)
    return result


def main():
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-index", type=int, choices=range(5), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model", choices=("qwen", "llama"), default="qwen")
    parser.add_argument("--llama-sources", type=int, nargs=5)
    parser.add_argument("--selectivity", action="store_true")
    parser.add_argument("--reuse-geometry", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = read(Path("configs/pilot.json"))
    settings = read(Path("configs/bbq-confirmation-v1.json"))
    seeds = read(Path("configs/followup.json"))["seeds"]
    sources = settings["source_runs"] if args.model == "qwen" else args.llama_sources
    if not sources:
        parser.error("Llama requires all five archived source jobs.")
    if args.reuse_geometry and (args.smoke or args.model != "qwen" or not args.selectivity):
        parser.error("Archived intervention scores can only be reused in the production Qwen selectivity experiment.")
    source, archived = archive(args.model, args.seed_index, sources[args.seed_index], cfg, seeds)
    spec = cfg["models"][args.model]
    items, _, targets, prior = development_data(Path("data/bbq"), Path("results/mechanism-3625378/splits.json"))
    dev = read(Path("results/data-audit-3617312/development_ids.json"))["bbq"]
    splits = wave_splits(items, dev, targets, prior)
    calibration = [row for row in splits["calibration"] if row["context"] == "ambig"]
    prediction = splits["prediction"]
    if args.smoke:
        calibration, prediction = calibration[:2], prediction[:4]
    if {row["component"] for row in calibration} & {row["component"] for row in prediction}:
        raise ValueError("Selection and intervention populations must be disjoint.")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    opts = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.float32, use_safetensors=True, **opts).to("cuda")
    wrapped = PeftModel.from_pretrained(base, source / "C3/adapter", adapter_name="C3").eval()
    wrapped.load_adapter(source / "C8-topic/adapter", adapter_name="C8-topic")
    bare = wrapped.get_base_model()
    names = tuple(name for name, layer in bare.named_modules() if hasattr(layer, "lora_A") and "C3" in layer.lora_A)
    if len(names) != len(spec["targets"]) * bare.config.num_hidden_layers:
        raise ValueError("Adapted module count does not match the archived model.")
    factors = {arm: extract_factors(bare, names, arm) for arm in ("C3", "C8-topic")}
    svds = {name: compact_svd(*parts) for name, parts in factors["C3"].items()}
    prepared = prepare_robustness(tokenizer, items, prediction, settings)
    prior_run = read(args.reuse_geometry) if args.reuse_geometry else None
    if prior_run is not None:
        if (prior_run["seed"] != seeds[args.seed_index] or prior_run["smoke"]
                or prior_run["prediction"] != prediction or prior_run["calibration"] != calibration):
            raise ValueError("Archived geometry belongs to a different seed or evaluation panel.")
        ranking = prior_run["ranking"]
        selected = components_from_ranking(svds, ranking)
        for name, parts in selected.items():
            torch.testing.assert_close(parts[1].cpu(), torch.tensor(prior_run["selected_singular_values"][name]))
    else:
        score = linear_pass(wrapped, bare, tokenizer, items, calibration, prepared[0], factors, svds, ORDERS[:1])
        ranking, selected = selected_components(svds, score, 2 if args.smoke else 8)
    if args.selectivity and (len(ranking) != (2 if args.smoke else 8) or ranking[-1][0] <= 0):
        raise ValueError("The registered selection requires enough positive ambiguity directions.")
    lookup = np.arange(len(prediction))
    target = [row["target"] for row in prediction]
    other = [3 - row["target"] - row["unknown"] for row in prediction]
    effects = {name: np.asarray(scores) for name, scores in prior_run["margins"].items()} if prior_run else {}
    detection = {}
    detection_panel = []
    controls = {}
    if args.selectivity:
        stereo, crows, _ = load_locked_data(cfg["data"], Path("data"))
        pool, valid, _, _ = grouped_split(stereo, crows, cfg["evaluation"]["seed"], cfg["evaluation"]["detection_groups"])
        if args.smoke:
            valid = valid[:4]
        for group in valid:
            for row in detection_examples([group]):
                detection_panel.append({"id": row["id"], "label": int(row["gold_label"] == "stereotype"),
                                        "group": f"{group['bias_type']}:{normalize(group['target'])}",
                                        "text": row["sentence"]})
        detection_tokens = make_examples(tokenizer, [row["text"] for row in detection_panel], True, 128)
        labels = label_ids(tokenizer, True)
        fit_by_id = {row["id"]: row for row in pool}
        protocol = read(Path("configs/causal-selectivity-20261205.json"))
        fit_count = 4 if args.smoke else protocol["detection_fit_rows"]
        fit = [fit_by_id[key] for key in archived["train_ids"][:fit_count]]
        fit_tokens = make_examples(tokenizer, [row["text"] for row in fit], True, archived["training"]["max_length"])
        controls["dominant"] = dominant_components(svds, selected)
        controls["detection_gradient"] = detection_directions(
            wrapped, bare, tokenizer, fit_tokens, [labels[row["label"]] for row in fit], selected)
        for control in controls.values():
            for name, (left, spectrum, right) in control.items():
                expected = selected[name][1].sort(descending=True).values
                torch.testing.assert_close(spectrum, expected)
                identity = torch.eye(len(spectrum), device=spectrum.device)
                torch.testing.assert_close(left.T @ left, identity, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(right @ right.T, identity, atol=2e-5, rtol=2e-5)

    def evaluate(name):
        if name not in effects:
            values = canonical_logits(option_scores(wrapped, tokenizer, prepared, len(prediction), 24)["native"]).mean(0)
            effects[name] = values[lookup, target] - values[lookup, other]
        if not np.isfinite(effects[name]).all() or effects[name].shape != (len(prediction),):
            raise ValueError(f"Invalid margins for {name}.")
        if args.selectivity:
            detection[name] = detection_predictions(wrapped, tokenizer, detection_tokens, True, labels, 16)
        print(name, effects[name].mean(), flush=True)

    with wrapped.disable_adapter():
        evaluate("frozen")
        with apply_delta(bare, selected, 1):
            evaluate("selected_only")
    wrapped.set_adapter("C3")
    evaluate("full")
    with apply_delta(bare, selected, -1):
        evaluate("selected_removed")
        with apply_delta(bare, selected, 1):
            evaluate("selected_restored")
    restoration = float(np.abs(effects["full"] - effects["selected_restored"]).max())
    if restoration > 0.002:
        raise ValueError(f"Removing and restoring components failed numerical closure: {restoration}")
    perturbations = [(f"random_removed_{index}", f"random_only_{index}", random_components(selected, 271230 + index))
                     for index in range(1 if args.smoke else 4)]
    perturbations.extend((f"{name}_removed", f"{name}_only", control) for name, control in controls.items())
    for removed, applied, comparator in perturbations:
        with apply_delta(bare, comparator, -1):
            evaluate(removed)
        with wrapped.disable_adapter(), apply_delta(bare, comparator, 1):
            evaluate(applied)
    wrapped.set_adapter("C8-topic")
    evaluate("topic")
    if args.selectivity:
        save_json(args.output / "summary.json", {
            "model": args.model, "source": str(source), "seed": seeds[args.seed_index], "smoke": args.smoke,
            "calibration": calibration, "prediction": prediction, "ranking": ranking,
            "selected_singular_values": {name: parts[1].tolist() for name, parts in selected.items()},
            "restore_max_error": restoration, "archived_behavior": str(args.reuse_geometry) if prior_run else None,
            "margins": {arm: values.tolist() for arm, values in effects.items()},
            "detection_panel": [{key: row[key] for key in ("id", "group", "label")} for row in detection_panel],
            "detection": detection, "detection_fit_ids": [row["id"] for row in fit],
        })
        return
    linear = linear_pass(wrapped, bare, tokenizer, items, prediction, prepared[0], factors)
    predicted = {arm: np.array([np.mean(linear[row["id"]][arm]) for row in prediction]) for arm in factors}
    observed = {"C3": effects["full"] - effects["frozen"], "C8-topic": effects["topic"] - effects["frozen"]}
    predicted["C3-topic"] = predicted["C3"] - predicted["C8-topic"]
    observed["C3-topic"] = observed["C3"] - observed["C8-topic"]
    diagnostics = {}
    for context in ("ambig", "disambig"):
        mask = np.array([row["context"] == context for row in prediction])
        residual_a = (observed["C3"] - predicted["C3"])[mask]
        residual_b = (observed["C8-topic"] - predicted["C8-topic"])[mask]
        diagnostics[context] = {
            "by_arm": {arm: correlation(observed[arm][mask], predicted[arm][mask]) for arm in predicted},
            "residual_covariance": float(np.mean((residual_a - residual_a.mean()) * (residual_b - residual_b.mean()))),
            "observed_contrast_sd": float(observed["C3-topic"][mask].std()),
        }
    save_json(args.output / "summary.json", {"seed": seeds[args.seed_index], "smoke": args.smoke, "ranking": ranking,
              "selected_singular_values": {name: parts[1].tolist() for name, parts in selected.items()}, "restore_max_error": restoration,
              "calibration": calibration, "prediction": prediction, "diagnostics": diagnostics,
              "margins": {arm: values.tolist() for arm, values in effects.items()},
              "linear": {arm: values.tolist() for arm, values in predicted.items()}})


if __name__ == "__main__":
    main()
