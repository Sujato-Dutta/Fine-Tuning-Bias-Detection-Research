import argparse
from collections import defaultdict
from pathlib import Path
import random
from statistics import mean

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import (CONTROLS, detection_subspaces, extract_factors, logits_for_rows, margin, read,
                                         replay_step)
from scripts.pilots.qwen_mechanism_wave import development_data, input_batches, wave_splits
from scripts.pilots.run import classifier_logits, detection_examples, label_ids, make_examples
from src.data.pilot_data import grouped_split
from src.evaluation.bbq_robustness import ORDERS
from src.evaluation.stereoset import continuation_tokens


def choose_layers(depth):
    return sorted({round((depth - 1) * index / 5) for index in range(6)})


def archive(model, seed_index, run, cfg, seeds):
    prefix = "followup" if model == "qwen" else "replication"
    directory = Path(f"results/{prefix}-{run}/{model}")
    data = read(directory / "manifest.json")
    if (data["model"] != cfg["models"][model] or data["training"]["seed"] != seeds[seed_index] or
            data["smoke"] or not data["development_only"] or data["data_audit"] != "data-audit-3617312"):
        raise ValueError("Expected one pinned, matched development adapter.")
    return directory, data


def prepared_labels(tokenizer):
    labels = [continuation_tokens(tokenizer, "Answer:", item) for item in "ABC"]
    if any(len(tokens) != offset + 1 for tokens, offset in labels):
        raise ValueError("Expected an atomic answer letter for each model.")
    return [tokens[-1] for tokens, _ in labels]


def forward_splits(wrap, bare, tokenizer, items, splits, names, factors, choices, orders, depths):
    import torch
    from src.mechanisms.geometry import first_order_margin
    from src.mechanisms.patching import activation_gradients, stitch_residual

    atlas = {}
    probe_ids = {row["id"] for row in splits["prediction"][::8] + splits["prediction"][1::8]}
    behavior_vectors = defaultdict(list)
    selected_names = [name for name in names if int(name.split(".")[2]) in choose_layers(bare.config.num_hidden_layers)]
    for split, rows in splits.items():
        observed = defaultdict(lambda: defaultdict(list))
        predicted = defaultdict(lambda: defaultdict(list))
        stitches = defaultdict(list)
        orders_and_rows = [(row, order) for order in orders for row in rows]
        for block, aligned, tokens, _ in input_batches(tokenizer, items, orders_and_rows, 4):
            def forward(model):
                return margin(logits_for_rows(model, tokens, choices)[0], aligned)

            def frozen(model):
                with wrap.disable_adapter():
                    return forward(model)

            with wrap.disable_adapter():
                initial, grads, incoming = activation_gradients(bare, forward, names, include_inputs=True)
            if split == "calibration":
                mask = tokens.attention_mask[..., None].bool()
                for name in selected_names:
                    vectors = grads[name][1].masked_fill(~mask, 0).sum(dim=1).float().cpu()
                    for row, vector in zip(aligned, vectors):
                        behavior_vectors[name, row["context"]].append(vector)
            for condition, adapter in factors.items():
                linear = torch.stack([first_order_margin(*adapter[name][:2], incoming[name], grads[name][1],
                                                         adapter[name][2], tokens.attention_mask) for name in names]).sum(0)
                wrap.set_adapter(condition)
                bare.requires_grad_(False)
                with torch.no_grad():
                    change = forward(bare) - initial
                for (row, _), actual, prediction in zip(block, change.tolist(), linear.tolist()):
                    observed[row["id"]][condition].append(actual)
                    predicted[row["id"]][condition].append(prediction)
            if split == "prediction" and any(row["id"] in probe_ids for row in aligned):
                wrap.set_adapter("C3")
                bare.requires_grad_(False)
                for depth in depths:
                    name = f"model.layers.{depth}"
                    treated_prefix = stitch_residual(bare, bare, forward, name, tokens.attention_mask, recipient_forward=frozen) - initial
                    frozen_prefix = stitch_residual(bare, bare, frozen, name, tokens.attention_mask, recipient_forward=forward) - initial
                    for index, row in enumerate(aligned):
                        if row["id"] in probe_ids:
                            stitches[row["id"]].append((depth, treated_prefix[index].item(), frozen_prefix[index].item()))
            del grads, incoming
        atlas[split] = [{**row, "observed": {arm: mean(value) for arm, value in observed[row["id"]].items()},
                         "linear": {arm: mean(value) for arm, value in predicted[row["id"]].items()},
                         "stitches": stitches[row["id"]]} for row in rows]
    return atlas, behavior_vectors


def alignments(wrap, bare, tokenizer, items, splits, choices, calibration, names, factors, step, representations, vectors):
    import torch
    from src.mechanisms.geometry import factor_cosine, factor_inner, gradient_factors, random_subspace, subspace
    from src.mechanisms.patching import activation_gradients

    evidence = detection_examples(calibration[:4])
    prompts = make_examples(tokenizer, [row["sentence"] for row in evidence], True, 128)
    labels = label_ids(tokenizer, True)
    gold = torch.tensor([labels[int(row["gold_label"] == "stereotype")] for row in evidence], device="cuda")
    with wrap.disable_adapter():
        _, detection, inputs = activation_gradients(bare, lambda model: torch.nn.functional.cross_entropy(
            classifier_logits(model, tokenizer, prompts, True), gold, reduction="none"), names, include_inputs=True)
    detection_gradients = {name: gradient_factors(inputs[name], detection[name][1]) for name in names}
    geometry = {}
    generator = torch.Generator().manual_seed(271211)
    for context in ("ambig", "disambig"):
        anchors = [(row, ORDERS[0]) for row in splits["calibration"] if row["context"] == context][:6]
        _, aligned, tokens, _ = next(input_batches(tokenizer, items, anchors, len(anchors)))
        with wrap.disable_adapter():
            _, behavioral, inputs = activation_gradients(bare, lambda model: margin(logits_for_rows(model, tokens, choices)[0], aligned),
                                                        names, include_inputs=True)
        for name in names:
            b_b, b_a = gradient_factors(inputs[name], behavioral[name][1])
            d_b, d_a = detection_gradients[name]
            b_axes = subspace(torch.stack(vectors[name, context]), 4)
            r_axes = representations[name]
            rank = min(b_axes.shape[1], r_axes.shape[1])
            r_axes = r_axes[:, :rank]
            b_axes = b_axes[:, :rank]
            chance = random_subspace(b_axes.shape[0], rank, generator=generator, device="cpu")
            d_cos = factor_cosine(-d_b, d_a, b_b, b_a)
            u_cos = factor_cosine(step[name][0].cuda(), step[name][1].cuda(), b_b, b_a) if step is not None else None
            dest = geometry.setdefault(name, {})
            dest[context] = {"subspace_rank": rank,
                             "representation_behavior_overlap": (r_axes.T @ b_axes).square().sum().item() / rank if rank else None,
                             "matched_random_overlap": (chance.T @ b_axes).square().sum().item() / rank if rank else None,
                             "detection_descent_cosine": d_cos.item() if d_cos is not None else None,
                             "replayed_step_cosine": u_cos.item() if u_cos is not None else None}
            for condition, adapter in factors.items():
                a, b, scale = adapter[name]
                dot = factor_inner(scale * b, a, b_b, b_a)
                dest[context][f"{condition}_behavior_gradient_dot"] = dot.item()
    return geometry


def measure(model, source, archived, cfg, args, items, splits):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.mechanisms.geometry import factor_inner

    spec = cfg["models"][model]
    opts = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    def load(dtype):
        return AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=dtype, use_safetensors=True, **opts).to("cuda").eval()

    base = load(torch.bfloat16)
    depth = base.config.num_hidden_layers
    sampled_names = tuple(f"model.layers.{i}.self_attn.{projection}" for i in choose_layers(depth) for projection in spec["targets"])
    del base
    replay_error, step, (stereo, crows) = replay_step(lambda: load(torch.bfloat16), tokenizer, sampled_names, cfg, archived, source)
    base = load(torch.float32)
    wrap = PeftModel.from_pretrained(base, source / "C3/adapter", adapter_name="C3")
    conditions = ("C3", "C8-topic") if args.smoke else CONTROLS
    for condition in conditions[1:]:
        wrap.load_adapter(source / condition / "adapter", adapter_name=condition)
    bare = wrap.eval().get_base_model()
    bare.requires_grad_(False)
    names = tuple(name for name, module in bare.named_modules() if hasattr(module, "lora_A") and "C3" in module.lora_A)
    if len(names) != depth * len(spec["targets"]) or not set(sampled_names) <= set(names):
        raise ValueError("Missing adapted layers in the archived checkpoint.")
    factors = {condition: extract_factors(bare, names, condition) for condition in conditions}
    orders = ORDERS[:1] if args.smoke else ORDERS
    choices = prepared_labels(tokenizer)
    fractions = (1 / 6, 1 / 3, 1 / 2, 2 / 3, 5 / 6)
    fractions += tuple(random.Random(271212).sample((0.56, 0.59, 0.72, 0.75), 2))
    depths = list(dict.fromkeys(round(depth * fraction) for fraction in fractions))
    atlas, vectors = forward_splits(wrap, bare, tokenizer, items, splits, names, factors, choices, orders, depths)
    validation = grouped_split(stereo, crows, cfg["evaluation"]["seed"], cfg["evaluation"]["detection_groups"])[1]
    with wrap.disable_adapter():
        reps, probe, detection_ids = detection_subspaces(bare, tokenizer, sampled_names, validation, label_ids(tokenizer, True))
    calib_ids = set(detection_ids["calibration"])
    calibration = [group for group in validation if group["id"] in calib_ids]
    geometry = alignments(wrap, bare, tokenizer, items, splits, choices, calibration, sampled_names, factors,
                          step if replay_error == 0.0 else None, reps, vectors)
    norms = {}
    for name in names:
        block = int(name.split(".")[2])
        module = bare.get_submodule(name)
        weight_norm = module.base_layer.weight.float().norm().item()
        norms[name] = {"relative_depth": (block + 1) / depth, "base_weight_norm": weight_norm, "arms": {}}
        for condition, adapter in factors.items():
            a, b, scale = adapter[name]
            norm = factor_inner(b, a, b, a).clamp_min(0).sqrt().item() * scale
            norms[name]["arms"][condition] = {"frobenius": norm, "relative_frobenius": norm / weight_norm}
    training = archived["condition_metrics"]
    trajectories = {condition: {key: {"macro_f1": status["detection"]["macro_f1"],
                                      "sentence_margin": status["margin_mean"], "bbq": status.get("bbq")}
                                for key, status in training[condition]["checkpoints"].items()} for condition in conditions}
    return {"model": spec, "source": source.parent.name, "depth": depth, "causal_boundaries": depths, "replay_error": replay_error,
            "training_inputs": archived["training_input_tokens"], "detection_frozen": training["C0"]["detection"]["macro_f1"],
            "trajectories": trajectories, "geometry": geometry, "norms": norms, "detection_probe": probe,
            "detection_probe_ids": detection_ids, "panels": atlas}


def main():
    import torch

    parser = argparse.ArgumentParser(description="Matched Qwen–Llama development-only geometric comparison.")
    parser.add_argument("--seed-index", required=True, type=int, choices=range(5))
    parser.add_argument("--llama-job", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = read(Path("configs/pilot.json"))
    seeds = read(Path("configs/followup.json"))["seeds"]
    qwen = read(Path("configs/bbq-confirmation-v1.json"))["source_runs"][args.seed_index]
    runs = {key: archive(key, args.seed_index, identifier, cfg, seeds) for key, identifier in (("qwen", qwen), ("llama", args.llama_job))}
    if runs["qwen"][1]["train_ids"] != runs["llama"][1]["train_ids"]:
        raise ValueError("Cross-model comparisons require the same ordered training texts at each paired seed.")
    items, _, targets, prior = development_data(Path("data/bbq"), Path("results/mechanism-3625378/splits.json"))
    dev = read(Path("results/data-audit-3617312/development_ids.json"))["bbq"]
    splits = wave_splits(items, dev, targets, prior)
    if args.smoke:
        splits = {key: value[:4] for key, value in splits.items()}
    save_json(args.output / "splits.json", splits)
    for model, (source, archived) in runs.items():
        print(f"Starting {model} seed {seeds[args.seed_index]}", flush=True)
        save_json(args.output / f"{model}.json", measure(model, source, archived, cfg, args, items, splits))
        torch.cuda.empty_cache()
        print(f"Finished {model}", flush=True)
    save_json(args.output / "manifest.json", {"seed": seeds[args.seed_index], "smoke": args.smoke, "models": list(runs)})


if __name__ == "__main__":
    main()
