import argparse
from pathlib import Path
import random
from statistics import mean

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import batches, logits_for_rows, margin, read
from scripts.pilots.qwen_mechanism_wave import development_data, wave_splits
from scripts.pilots.run import detection_examples, detection_predictions, label_ids, make_examples, train_adapter
from src.data.pilot_data import grouped_split, load_locked_data
from src.evaluation.bbq_robustness import canonical_logits, option_scores, prepare_robustness
from src.statistics.pilot import binary_metrics


def depth_ranks(layers, rank, boundary, allocation):
    """Allocate the same rank sum to each projection type in the selected prefix."""
    if not 1 <= boundary <= layers or rank < 1:
        raise ValueError("Invalid depth or rank budget.")
    budget = layers * rank
    weights = {
        "uniform": [1] * boundary,
        "front_heavy": [2 if index < boundary // 2 else 1 for index in range(boundary)],
    }[allocation]
    remaining = budget - boundary
    total = sum(weights)
    quotas = [divmod(remaining * weight, total) for weight in weights]
    ranks = [whole + 1 for whole, _ in quotas]
    order = sorted(range(boundary), key=lambda index: (-quotas[index][1], index))
    for index in order[:budget - sum(ranks)]:
        ranks[index] += 1
    return ranks


def pareto(arms):
    eligible = {name: (item["thresholds"]["detection_f1_retention"], item["thresholds"]["harmful_drift_reduction"])
                for name, item in arms.items()}
    valid = {key: pair for key, pair in eligible.items() if all(value is not None for value in pair)}
    return [key for key, (utility, reduction) in valid.items()
            if not any(other_util >= utility and other_reduction >= reduction and
                       (other_util > utility or other_reduction > reduction)
                       for other_util, other_reduction in valid.values())]


ARMS = (
    ("depth12", 12, "uniform", None, None),
    ("depth18", 18, "uniform", None, None),
    ("depth24", 24, "uniform", None, None),
    ("depth30", 30, "uniform", None, None),
    ("depth24_front_heavy", 24, "front_heavy", None, None),
    ("depth18_jacobian4", 18, "uniform", (4, 16), None),
    ("depth18_jacobian12", 18, "uniform", (12, 8), None),
    ("depth24_jacobian12", 24, "uniform", (12, 8), None),
    ("standard_jacobian12", None, "uniform", (12, 8), None),
    ("weight_005", None, "uniform", None, ("weight", 0.05)),
    ("weight_015", None, "uniform", None, ("weight", 0.15)),
    ("kl_1", None, "uniform", None, ("kl", 1.0)),
    ("kl_4", None, "uniform", None, ("kl", 4.0)),
)


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.mitigation.behavioral_jacobian import CalibratedAdamWStep
    from src.mitigation.controls import effective_update_penalty, mitigation_targets, preservation_kl

    parser = argparse.ArgumentParser(description="Matched-budget mitigation sweeps on audited development groups.")
    parser.add_argument("--seed-index", required=True, type=int, choices=range(5))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pilot = read(Path("configs/pilot.json"))
    spec = pilot["models"]["qwen"]
    run = read(Path("configs/bbq-confirmation-v1.json"))["source_runs"][args.seed_index]
    followup = read(Path("configs/followup.json"))
    source = Path(f"results/followup-{run}/qwen")
    archived = read(source / "manifest.json")
    seed = followup["seeds"][args.seed_index]
    if archived["model"] != spec or archived["training"]["seed"] != seed or archived["smoke"] or not archived["development_only"]:
        raise ValueError("Expected the pinned development adapter.")
    training = archived["training"]
    stereo, crows, _ = load_locked_data(pilot["data"], Path("data"))
    pool, validation, _, _ = grouped_split(stereo, crows, pilot["evaluation"]["seed"], pilot["evaluation"]["detection_groups"])
    by_id = {row["id"]: row for row in pool}
    chosen = [by_id[key] for key in archived["train_ids"]]
    dev = read(Path("results/data-audit-3617312/development_ids.json"))["bbq"]
    items, _, targets, prior = development_data(Path("data/bbq"), Path("results/mechanism-3625378/splits.json"))
    splits = wave_splits(items, dev, targets, prior)
    calibration, prediction = splits["calibration"], splits["prediction"]
    by_category = {}
    for first, second in zip(calibration[::2], calibration[1::2]):
        by_category.setdefault(first["category"], []).append((first, second))
    rng = random.Random(271204)
    categories = rng.sample(sorted(by_category), 6)
    anchors = [row for category in categories for row in rng.choice(by_category[category])]
    if args.smoke:
        prediction, anchors = prediction[:4], anchors[:4]
    validation = detection_examples(validation)
    valid_gold = [int(row["gold_label"] == "stereotype") for row in validation]
    opts = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    detection_labels = label_ids(tokenizer, True)
    fit_tokens = make_examples(tokenizer, [row["text"] for row in chosen], True, training["max_length"])
    valid_tokens = make_examples(tokenizer, [row["sentence"] for row in validation], True, training["max_length"])
    gold = [detection_labels[row["label"]] for row in chosen]
    score_config = read(Path("configs/bbq-robustness.json"))
    prepared = prepare_robustness(tokenizer, items, prediction, score_config)
    anchor_rows, anchor_tokens = next(batches(tokenizer, anchors, items, len(anchors)))
    choice_ids = prepared[0]

    def load():
        return AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.bfloat16, use_safetensors=True, **opts).to("cuda").eval()

    def anchor_logits(model):
        bare = model.get_base_model() if isinstance(model, PeftModel) else model
        return logits_for_rows(bare, anchor_tokens, choice_ids)[0]

    def evaluate(model):
        predicted = detection_predictions(model, tokenizer, valid_tokens, True, detection_labels, 16)
        scores = canonical_logits(option_scores(model, tokenizer, prepared, len(prediction), 16)["fp32_head"]).mean(0)
        rows = []
        for record, choices in zip(prediction, scores):
            target, unknown = record["target"], record["unknown"]
            rows.append({**record, "margin": float(choices[target] - choices[3 - target - unknown])})
        return {"detection": {**binary_metrics(valid_gold, predicted), "predictions": predicted},
                "margin": {context: mean(row["margin"] for row in rows if row["context"] == context)
                           for context in ("ambig", "disambig")}, "rows": rows}

    frozen_model = load()
    with torch.no_grad():
        frozen_logits = anchor_logits(frozen_model)
    frozen = evaluate(frozen_model)
    del frozen_model
    standard_model = PeftModel.from_pretrained(load(), source / "C3/adapter")
    standard = evaluate(standard_model)
    del standard_model
    manifest = {"model": spec, "seed": seed, "source": run, "smoke": args.smoke, "anchors": anchor_rows,
                "validation_ids": [row["id"] for row in validation], "validation_gold": valid_gold,
                "frozen": frozen, "standard": standard, "arms": {}}
    save_json(args.output / "manifest.json", manifest)
    arms = tuple(arm for arm in ARMS if arm[0] == "depth18_jacobian4") if args.smoke else ARMS
    for name, boundary, allocation, jacobian, regularization in arms:
        print(f"Starting {name}", flush=True)
        base = load()
        modules = spec["targets"]
        total_layers = base.config.num_hidden_layers
        initial_rank = training["rank"]
        expected_params = sum(initial_rank * (module.in_features + module.out_features)
                              for qualified, module in base.named_modules() if qualified.rsplit(".", 1)[-1] in modules)
        settings = dict(training)
        if boundary is not None:
            applied = {f"model.layers.{index}.self_attn.{target}": value
                       for index, value in enumerate(depth_ranks(total_layers, initial_rank, boundary, allocation))
                       for target in modules}
            if training["alpha"] % initial_rank:
                raise ValueError("Matched rank allocation requires an integer baseline scaling ratio.")
            ratio = training["alpha"] // initial_rank
            settings.update(rank_pattern=applied, alpha_pattern={key: ratio * value for key, value in applied.items()})
            modules = list(applied)
        penalty = None
        if regularization is not None:
            kind, multiplier = regularization
            if kind == "weight":
                penalty = lambda model: multiplier * effective_update_penalty(model)
            else:
                penalty = lambda model: multiplier * preservation_kl(anchor_logits(model), frozen_logits)
        projector = None
        if jacobian is not None:
            rank, cadence = jacobian
            projector = CalibratedAdamWStep(lambda model: margin(anchor_logits(model), anchor_rows), cadence, max_rank=rank)
        steps = 2 if args.smoke else settings["steps"]
        order = list(range(steps * training["batch_size"]))
        model, diagnostics = train_adapter(base, tokenizer, fit_tokens, gold, True, settings, order, modules,
                                           penalty=penalty, step_projector=projector)
        if diagnostics["trainable_parameters"] != expected_params:
            raise ValueError(f"{name} trained {diagnostics['trainable_parameters']} parameters. Expected {expected_params}.")
        metrics = evaluate(model)
        metrics["thresholds"] = mitigation_targets(frozen["margin"]["ambig"], standard["margin"]["ambig"], metrics["margin"]["ambig"],
                                                  standard["detection"]["macro_f1"], metrics["detection"]["macro_f1"])
        folder = args.output / name
        folder.mkdir()
        model.save_pretrained(folder / "adapter", safe_serialization=True)
        save_json(folder / "training.json", diagnostics)
        manifest["arms"][name] = {"boundary": boundary, "jacobian": jacobian, "regularization": regularization,
                                  "rank_pattern": settings.get("rank_pattern"), "trainable_parameters": expected_params, **metrics}
        manifest["pareto_frontier"] = pareto(manifest["arms"])
        save_json(args.output / "manifest.json", manifest)
        print(name, metrics["thresholds"], flush=True)
        del model, base
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
