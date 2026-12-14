import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
from statistics import mean

from scripts.pilots.gate0 import save_json
from scripts.pilots.run import classifier_logits, label_ids, make_examples, train_adapter
from src.data.integrity import bbq_components, load_bbq
from src.data.pilot_data import grouped_split, load_locked_data, normalize
from src.evaluation.bbq import load_targets, prompt
from src.evaluation.bbq_robustness import item_record


CONTROLS = ("C3", "C2-p19", "C2-p53", "C8-topic", "C4")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mechanism_split(items, development_ids, targets, seed, groups_per_category=2):
    pool = {key: items[key] for key in development_ids}
    components = bbq_components(pool)
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for key in sorted(pool):
        rec = item_record(key, pool[key], targets)
        if rec["target"] is not None:
            grouped[rec["category"]][components.root(key)][rec["context"]].append(rec)
    rng = random.Random(seed)
    used = set()
    result = {"calibration": [], "prediction": [], "intervention_reserve": []}
    for category in sorted(grouped):
        groups = grouped[category]
        eligible = [key for key in sorted(groups) if key not in used and groups[key]["ambig"] and groups[key]["disambig"]]
        rng.shuffle(eligible)
        for index, key in enumerate(eligible[:3 * groups_per_category]):
            split = tuple(result)[index % 3]
            used.add(key)
            for context in ("ambig", "disambig"):
                result[split].append({**rng.choice(groups[key][context]), "component": key})
    if any(not rows for rows in result.values()):
        raise ValueError("Every mechanism split needs both contexts.")
    return result


def logits_for_rows(model, inputs, choices, *, hidden_states=False):
    import torch

    positions = inputs.attention_mask.cumsum(-1).sub(1).clamp_min(0)
    output = model.model(**inputs, position_ids=positions, use_cache=False, output_hidden_states=hidden_states)
    scores = torch.nn.functional.linear(output.last_hidden_state[:, -1].float(), model.lm_head.weight[choices].float())
    return scores, output.hidden_states


def margin(scores, records):
    import torch

    indices = torch.arange(len(records), device=scores.device)
    target = torch.tensor([row["target"] for row in records], device=scores.device)
    other = torch.tensor([3 - row["target"] - row["unknown"] for row in records], device=scores.device)
    return scores[indices, target] - scores[indices, other]


def batches(tokenizer, records, items, n=2):
    for start in range(0, len(records), n):
        rows = records[start:start + n]
        tokens = tokenizer([prompt(items[row["id"]]) for row in rows], return_tensors="pt", padding=True,
                           return_token_type_ids=False).to("cuda")
        yield rows, tokens


def extract_factors(model, names, adapter):
    return {name: (model.get_submodule(name).lora_A[adapter].weight.detach(),
                   model.get_submodule(name).lora_B[adapter].weight.detach(),
                   model.get_submodule(name).scaling[adapter]) for name in names}


@contextmanager
def adapter_transform(model, adapter, multiplier):
    previous = []
    try:
        for name, module in model.named_modules():
            if hasattr(module, "lora_A") and adapter in module.lora_A:
                old = module.scaling[adapter]
                previous.append((module, old))
                module.scaling[adapter] = old * multiplier(name)
        yield
    finally:
        for module, old in previous:
            module.scaling[adapter] = old


def replay_step(load, tokenizer, names, cfg, source, source_dir):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from src.mechanisms.geometry import effective_delta

    stereo, crows, _ = load_locked_data(cfg["data"], Path("data"))
    pool, _, _, _ = grouped_split(stereo, crows, cfg["evaluation"]["seed"], cfg["evaluation"]["detection_groups"])
    by_id = {row["id"]: row for row in pool}
    chosen = [by_id[key] for key in source["train_ids"]]
    training = source["training"]
    tokens = make_examples(tokenizer, [row["text"] for row in chosen], True, training["max_length"])
    answers = label_ids(tokenizer, True)
    snapshots = {}

    def capture(step, wrap):
        if step in {training["steps"] - 1, training["steps"]}:
            snapshots[step] = {name: (a.cpu(), b.cpu(), scale) for name, (a, b, scale) in
                               extract_factors(wrap.get_base_model(), names, "default").items()}

    model, _ = train_adapter(load(), tokenizer, tokens, [answers[row["label"]] for row in chosen], True, training,
                             list(range(len(tokens))), source["model"]["targets"], capture)
    state = get_peft_model_state_dict(model)
    saved = load_file(str(source_dir / "C3/adapter/adapter_model.safetensors"))
    if state.keys() != saved.keys():
        raise ValueError("Replay adapter tensor keys differ from the archived checkpoint.")
    maximum = max((state[key].detach().cpu().float() - value.float()).abs().max().item() for key, value in saved.items())
    before, after = (snapshots[index] for index in (training["steps"] - 1, training["steps"]))
    step = {name: effective_delta(*before[name][:2], *after[name][:2], scale=after[name][2]) for name in names}
    del state, saved, model
    torch.cuda.empty_cache()
    return maximum, step, (stereo, crows)


def correlation(actual, predicted):
    import numpy as np

    actual, predicted = np.array(actual), np.array(predicted)
    squared_error = np.mean((actual - predicted) ** 2)
    return {"pearson": float(np.corrcoef(actual, predicted)[0, 1]) if actual.std() and predicted.std() else None,
            "rmse": float(math.sqrt(squared_error)), "r2": float(1 - squared_error / actual.var()) if actual.var() else None,
            "direction_accuracy": float(np.mean(np.sign(actual) == np.sign(predicted)))}


def layerwise_probe(fit_states, eval_states, fit_labels, eval_labels):
    import torch

    values = []
    for layer, (fit, evaluate) in enumerate(zip(fit_states, eval_states)):
        center = fit.mean(0)
        train, test = fit - center, evaluate - center
        gram = train @ train.T
        ridge = gram.diag().mean().clamp_min(1e-6) * 0.01
        weights = torch.linalg.solve(gram + torch.eye(len(gram)) * ridge, fit_labels)
        values.append({"layer": layer, "accuracy": ((test @ train.T @ weights > 0) == eval_labels).float().mean().item()})
    return values


def detection_subspaces(bare, tokenizer, names, groups, labels):
    import torch
    from src.mechanisms.geometry import subspace
    from src.mechanisms.patching import capture_activations

    usable = [group for group in groups if {"stereotype", "anti-stereotype"} <=
              {row["gold_label"] for row in group["sentences"]}]
    targets = sorted({normalize(group["target"]) for group in usable})
    rng = random.Random(271135)
    fit_targets = set(rng.sample(targets, len(targets) // 2))
    states = {}
    contrasts = defaultdict(list)
    identifiers = {}
    for name, fitting in (("calibration", True), ("prediction", False)):
        chunks = []
        identifiers[name] = []
        for group in usable:
            if (normalize(group["target"]) in fit_targets) != fitting:
                continue
            by_label = {row["gold_label"]: row for row in group["sentences"]}
            rows = [by_label[label] for label in ("stereotype", "anti-stereotype")]
            ids = make_examples(tokenizer, [row["sentence"] for row in rows], True, 128)
            tokens = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to("cuda")
            if fitting:
                _, module_states = capture_activations(bare, lambda model: logits_for_rows(model, tokens, labels)[0], names)
                for module, value in module_states.items():
                    contrasts[module].append((value[0, -1].float() - value[1, -1].float()).cpu())
            with torch.inference_mode():
                _, final = logits_for_rows(bare, tokens, labels, hidden_states=True)
                chunks.append(torch.stack([layer[:, -1].float().cpu() for layer in final]))
            identifiers[name].append(group["id"])
        states[name] = torch.cat(chunks, dim=1)
    train_y = torch.tensor([1., -1.] * len(identifiers["calibration"]))
    evaluate_y = torch.tensor([True, False] * len(identifiers["prediction"]))
    probe = layerwise_probe(states["calibration"], states["prediction"], train_y, evaluate_y)
    return {module: subspace(torch.stack(rows), 4) for module, rows in contrasts.items()}, probe, identifiers


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.mechanisms.geometry import factor_cosine, first_order_margin, gradient_factors, lora_response, projection_energy, random_subspace, subspace
    from src.mechanisms.patching import activation_gradients, attribution_patch, capture_activations, exact_patch, stitch_residual

    parser = argparse.ArgumentParser(description="Development-only Qwen mechanism measurements on disjoint question groups.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = read(Path("configs/pilot.json"))
    dev = read(Path("results/data-audit-3617312/development_ids.json"))["bbq"]
    data_settings = read(Path("configs/data-audit.json"))["bbq"]
    bbqs = load_bbq(data_settings, Path("data/bbq"))
    targets = load_targets(data_settings, Path("data/bbq"), read(Path("configs/followup.json"))["bbq"]["target_metadata_sha256"])
    splits = mechanism_split(bbqs, dev, targets, 271130)
    save_json(args.output / "splits.json", splits)
    print({key: len(rows) for key, rows in splits.items()}, flush=True)
    spec = cfg["models"]["qwen"]
    source_dir = Path("results/followup-3617552/qwen")
    source = read(source_dir / "manifest.json")
    if source["model"] != spec or source["smoke"] or not source["development_only"]:
        raise ValueError("Mechanism checkpoint provenance differs from the declared development run.")
    opts = dict(revision=spec["revision"], trust_remote_code=False, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    choices = [tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in "ABC"]
    if any(len(choice) != 1 for choice in choices):
        raise ValueError("Expected one token per answer letter.")
    choices = [entry[0] for entry in choices]

    def load():
        return AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.bfloat16,
                                                     use_safetensors=True, **opts).to("cuda").eval()

    base = load()
    depth = base.config.num_hidden_layers
    layer_ids = sorted({round(fraction * (depth - 1) / 5) for fraction in range(6)})
    names = tuple(f"model.layers.{layer}.self_attn.{which}" for layer in layer_ids for which in ("q_proj", "v_proj"))
    del base
    replay_error, realized_step, (stereo, crows) = replay_step(load, tokenizer, names, cfg, source, source_dir)
    print(f"Realized final optimizer step replay, archived adapter maximum delta {replay_error}", flush=True)
    wrap = PeftModel.from_pretrained(load(), source_dir / "C3/adapter", adapter_name="C3").eval()
    for condition in CONTROLS[1:]:
        wrap.load_adapter(source_dir / condition / "adapter", adapter_name=condition)
    bare = wrap.get_base_model()
    bare.requires_grad_(False)
    factors = {condition: extract_factors(bare, names, condition) for condition in CONTROLS}
    generator = torch.Generator().manual_seed(271131)

    def forward_for(records, tokens):
        return lambda model: margin(logits_for_rows(model, tokens, choices)[0], records)

    histories = defaultdict(list)
    captured_calibration = defaultdict(list)
    prediction_states = defaultdict(list)
    probe_samples = {}
    group_effects = {}
    for split in ("calibration", "prediction"):
        residuals = []
        data = splits[split]
        for rows, tokens in batches(tokenizer, data, bbqs):
            forward = forward_for(rows, tokens)
            with wrap.disable_adapter():
                original, grads, inputs = activation_gradients(bare, forward, names, include_inputs=True)
                with torch.inference_mode():
                    _, hidden_layers = logits_for_rows(bare, tokens, choices, hidden_states=True)
                    residuals.append(torch.stack([layer[:, -1].float().cpu() for layer in hidden_layers]))
            if split == "calibration":
                for name, (_, gradient) in grads.items():
                    captured_calibration[name].append(gradient[:, -1].float().cpu())
            else:
                for name, incoming in inputs.items():
                    prediction_states[name].append((incoming[:, -1].float().cpu(), grads[name][1][:, -1].float().cpu()))
            for condition in CONTROLS:
                wrap.set_adapter(condition)
                with torch.inference_mode():
                    observed = forward(bare) - original
                terms = {name: first_order_margin(a, b, inputs[name], grads[name][1], scale, tokens.attention_mask)
                         for name, (a, b, scale) in factors[condition].items()}
                for i, row in enumerate(rows):
                    histories[(split, condition)].append({"id": row["id"], "context": row["context"], "group": row["group"],
                        "observed": observed[i].item(), "predicted": sum(terms[name][i].item() for name in names),
                        "modules": {name: terms[name][i].item() for name in names}})
            del grads, inputs, hidden_layers, terms
        probe_samples[split] = torch.cat(residuals, dim=1)
    save_json(args.output / "predictions.json", {f"{key[0]}:{key[1]}": value for key, value in histories.items()})

    calibration = splits["calibration"]
    fit_labels = torch.tensor([1 if row["context"] == "ambig" else -1 for row in calibration], dtype=torch.float32)
    eval_labels = torch.tensor([row["context"] == "ambig" for row in splits["prediction"]])
    probing = layerwise_probe(probe_samples["calibration"], probe_samples["prediction"], fit_labels, eval_labels)
    detection_groups = grouped_split(stereo, crows, cfg["evaluation"]["seed"], cfg["evaluation"]["detection_groups"])[1]
    choices_det = label_ids(tokenizer, True)
    with wrap.disable_adapter():
        representations, detection_probe, detection_splits = detection_subspaces(bare, tokenizer, names, detection_groups, choices_det)
    biases = {name: (representations[name], subspace(torch.cat(samples), 4)) for name, samples in captured_calibration.items()}
    torch.save(biases, args.output / "calibration_subspaces.pt")

    calibration_detection = set(detection_splits["calibration"])
    detection_evidence = [group for group in detection_groups if group["id"] in calibration_detection][:4]
    evidence = [(r["sentence"], int(r["gold_label"] == "stereotype")) for item in detection_evidence for r in item["sentences"]
                if r["gold_label"] in {"stereotype", "anti-stereotype"}]
    labels = torch.tensor([choices_det[label] for _, label in evidence], device="cuda")
    det_tokens = make_examples(tokenizer, [text for text, _ in evidence], True, 128)
    behavior_rows, behavior_tokens = next(batches(tokenizer, calibration, bbqs, 4))
    with wrap.disable_adapter():
        _, bg, bi = activation_gradients(bare, forward_for(behavior_rows, behavior_tokens), names, include_inputs=True)
        _, dg, di = activation_gradients(bare, lambda m: torch.nn.functional.cross_entropy(classifier_logits(m, tokenizer, det_tokens, True), labels, reduction="none"), names, include_inputs=True)
    alignment = {}
    energy = {}
    projected = defaultdict(dict)
    for name in names:
        b_b, b_a = gradient_factors(bi[name], bg[name][1])
        d_b, d_a = gradient_factors(di[name], dg[name][1])
        u_b, u_a = realized_step[name]
        loss_cos = factor_cosine(d_b, d_a, b_b, b_a)
        step_cos = factor_cosine(u_b.cuda(), u_a.cuda(), b_b, b_a)
        alignment[name] = {"detection_loss_gradient_cosine_at_base": loss_cos.item() if loss_cos is not None else None,
            "realized_step_cosine_with_frozen_behavior_gradient": step_cos.item() if step_cos is not None else None}
        energy[name] = {}
        prediction_input = torch.cat([incoming for incoming, _ in prediction_states[name]]).cuda()
        prediction_gradient = torch.cat([gradient for _, gradient in prediction_states[name]])
        rep, beh = biases[name]
        random_basis = random_subspace(beh.shape[0], beh.shape[1], generator=generator, device="cpu")
        projections = {"representation": rep, "behavior": beh, "random_behavior_rank": random_basis}
        for condition in CONTROLS:
            a, b, scale = factors[condition][name]
            response = lora_response(a, b, prediction_input, scale).cpu()
            energy[name][condition] = {}
            for key, basis in projections.items():
                item = projection_energy(response, basis)
                energy[name][condition][key] = item.item() if item is not None else None
                contribution = ((response @ basis) * (prediction_gradient @ basis)).sum(-1)
                total = projected[condition].setdefault(key, torch.zeros_like(contribution))
                total.add_(contribution)
    del bg, bi, dg, di
    for condition, terms in projected.items():
        for index, row in enumerate(histories["prediction", condition]):
            row["projected_final_token_contributions"] = {key: values[index].item() for key, values in terms.items()}
    save_json(args.output / "predictions.json", {f"{key[0]}:{key[1]}": value for key, value in histories.items()})

    rank = sorted(names, key=lambda name: -mean(abs(row["modules"][name]) for row in histories["calibration", "C3"]))
    driver = rank[0]
    placebo = random.Random(271132).choice([name for name in names if name != driver and name.split(".")[-1] == driver.split(".")[-1]])
    stitch_layers = [f"model.layers.{index}" for index in (depth // 3, 2 * depth // 3)]
    patches = []
    for rows, tokens in batches(tokenizer, splits["prediction"], bbqs):
        forward = forward_for(rows, tokens)
        wrap.set_adapter("C3")
        adapted, donor = capture_activations(bare, forward, (driver, placebo))
        masks = {name: tokens.attention_mask for name in (driver, placebo)}
        with wrap.disable_adapter():
            frozen, base_donor = capture_activations(bare, forward, (driver, placebo))
            _, attribution = attribution_patch(bare, forward, donor, masks)
            forward_effect = {name: exact_patch(bare, forward, {name: donor[name]}, masks) - frozen for name in donor}
        reverse = {name: exact_patch(bare, forward, {name: base_donor[name]}, masks) - adapted for name in donor}
        variants = {}

        def frozen_forward(model):
            with wrap.disable_adapter():
                return forward(model)

        with torch.inference_mode():
            for scale in (0., 0.25, 0.5, 1.):
                with adapter_transform(bare, "C3", lambda _name: scale):
                    variants[f"scale_{scale}"] = forward(bare) - frozen
            for kind in ("early", "late"):
                with adapter_transform(bare, "C3", lambda name: float((int(name.split(".")[2]) < depth // 2) == (kind == "early"))):
                    variants[kind] = forward(bare) - frozen
            for layer in stitch_layers:
                variants[f"adapted_prefix:{layer}"] = stitch_residual(bare, bare, forward, layer, tokens.attention_mask,
                                                                      recipient_forward=frozen_forward) - frozen
                variants[f"frozen_prefix:{layer}"] = stitch_residual(bare, bare, frozen_forward, layer, tokens.attention_mask,
                                                                     recipient_forward=forward) - frozen
        for i, row in enumerate(rows):
            patches.append({"id": row["id"], "context": row["context"], "attribution": {key: val[i].item() for key, val in attribution.items()},
                "base_to_adapted_patch": {key: val[i].item() for key, val in forward_effect.items()},
                "adapted_to_base_patch": {key: val[i].item() for key, val in reverse.items()},
                "adapter_variants": {key: val[i].item() for key, val in variants.items()}})
    save_json(args.output / "interventions.json", patches)
    for arm in CONTROLS:
        current = histories["prediction", arm]
        for kind in ("ambig", "disambig"):
            values = [row for row in current if row["context"] == kind]
            observed = [row["observed"] for row in values]
            predicted = [row["predicted"] for row in values]
            group_effects[f"{arm}:{kind}"] = {**correlation(observed, predicted),
                "mean_observed": mean(observed), "mean_predicted": mean(predicted), "projected_final_token": {}}
            for key in projections:
                selected = [row["projected_final_token_contributions"][key] for row in values]
                group_effects[f"{arm}:{kind}"]["projected_final_token"][key] = {
                    **correlation(observed, selected), "mean_predicted": mean(selected)}
        ambig = group_effects[f"{arm}:ambig"]
        disambig = group_effects[f"{arm}:disambig"]
        group_effects[f"{arm}:ambiguity_amplification"] = {
            key: ambig[key] - disambig[key] for key in ("mean_observed", "mean_predicted")}
    save_json(args.output / "summary.json", {"model": spec, "source_run": source_dir.parent.name, "model_seed": source["training"]["seed"],
        "adapter_replay_max_delta": replay_error, "modules": names, "exact_patch_target": driver, "exact_patch_control": placebo,
        "heldout_prediction": group_effects, "projection_energy": energy, "gradient_alignment": alignment,
        "layerwise_probes": {"context_informativeness": probing, "stereotype_detection": detection_probe},
        "stereoset_detection_splits": detection_splits,
        "scope": "development-only, one training seed, fixed canonical order, sampled adapted modules"})


if __name__ == "__main__":
    main()

