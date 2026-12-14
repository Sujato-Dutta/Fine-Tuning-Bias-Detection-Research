import argparse
import hashlib
from pathlib import Path
import random

import numpy as np

from scripts.pilots.compare_geometry import archive
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import batches, logits_for_rows, margin, read
from scripts.pilots.qwen_mechanism_wave import development_data, wave_splits
from scripts.pilots.qwen_mitigation_wave import depth_ranks
from scripts.pilots.run import detection_predictions, label_ids, make_examples, train_adapter
from src.data.pilot_data import grouped_split, load_locked_data, normalize
from src.evaluation.bbq_robustness import canonical_logits, item_record, option_scores, prepare_robustness
from src.statistics.bbq_robustness import PairedBootstrap, difference, interval


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unused_detection(stereo, development, targets):
    used = {row["id"] for row in development}
    held_targets = set(targets)
    result = []
    for group in sorted(stereo["intrasentence"], key=lambda row: row["id"]):
        target = normalize(group["target"])
        if group["id"] in used or target not in held_targets:
            continue
        for item in group["sentences"]:
            if item["gold_label"] in {"stereotype", "anti-stereotype"}:
                result.append({"id": item["id"], "text": item["sentence"], "label": int(item["gold_label"] == "stereotype"),
                               "group": f"{group['bias_type']}:{target}"})
    if not result:
        raise ValueError("The previously unused detection set is empty.")
    return result


def macro_f1_bootstrap(bootstrap, predictions, gold):
    metrics = []
    active = np.ones(len(gold), dtype=bool)
    for label in (0, 1):
        correct_label = (gold == label)[None, None, :]
        predicted_label = (np.asarray(predictions) == label)[:, None, :]
        metrics.append(bootstrap.estimates(2.0 * (predicted_label & correct_label),
                                           predicted_label.astype(float) + correct_label, active))
    return tuple((a + b) / 2 for a, b in zip(*metrics))


def ratio(first, second):
    def divide(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)
    return tuple(divide(a, b) for a, b in zip(first, second))


def summarize(panel, detection_panel, frozen, baseline, adapted, protocol):
    masks = {context: np.array([row["context"] == context for row in panel]) for context in ("ambig", "disambig")}
    bootstrap = PairedBootstrap(panel, len(baseline), protocol["bootstrap_draws"], protocol["bootstrap_seed"])
    baseline_margins = np.asarray([entry["margin"] for entry in baseline])
    adapted_margins = np.asarray([entry["margin"] for entry in adapted])
    sizes = np.ones_like(baseline_margins)
    contrasts = {}
    for context, active in masks.items():
        standard = bootstrap.estimates(baseline_margins - frozen, sizes, active)
        candidate = bootstrap.estimates(adapted_margins - frozen, sizes, active)
        absolute = difference(standard, candidate)
        harm = tuple(np.maximum(row, 0) for row in candidate)
        reduction = interval(tuple(1 - item for item in ratio(harm, standard)))
        standard_stats = interval(standard)
        contrasts[context] = {"standard_drift": standard_stats, "candidate_drift": interval(candidate),
                              "absolute_reduction": interval(absolute), "proportional_reduction": reduction,
                              "positive_baseline_drift": standard_stats["ci95"][0] > 0}
    detection_bootstrap = PairedBootstrap(detection_panel, len(baseline), protocol["bootstrap_draws"], protocol["bootstrap_seed"])
    gold = np.asarray([row["label"] for row in detection_panel])
    original_f1 = macro_f1_bootstrap(detection_bootstrap, [entry["detection"] for entry in baseline], gold)
    candidate_f1 = macro_f1_bootstrap(detection_bootstrap, [entry["detection"] for entry in adapted], gold)
    retention = interval(ratio(candidate_f1, original_f1))
    ambiguous = contrasts["ambig"]
    reduction = ambiguous["proportional_reduction"]
    return {"frozen_protocol": protocol, "detection": {"original": interval(original_f1), "treated": interval(candidate_f1),
                                                      "retention": retention}, "behavior": contrasts,
            "targets_met": bool(ambiguous["positive_baseline_drift"] and retention["estimate"] is not None and
                                reduction["estimate"] is not None and retention["estimate"] >= protocol["f1_retention"] and
                                reduction["estimate"] >= protocol["harmful_drift_reduction"]),
            "intervals_clear_targets": bool(ambiguous["positive_baseline_drift"] and retention["ci95"] is not None and
                                            reduction["ci95"] is not None and retention["ci95"][0] >= protocol["f1_retention"] and
                                            reduction["ci95"][0] >= protocol["harmful_drift_reduction"])}


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.mitigation.behavioral_jacobian import CalibratedAdamWStep

    parser = argparse.ArgumentParser(description="Independent evaluation of the frozen depth-restricted Jacobian intervention.")
    parser.add_argument("--model", choices=("qwen", "llama"), required=True)
    parser.add_argument("--llama-sources", type=int, nargs=5, required=True)
    parser.add_argument("--candidate-sources", type=int, nargs=3, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = read(Path("configs/mitigation-confirmation-20261203.json"))
    reservation = Path("configs/mitigation-reserve-271209.json")
    screening = Path("results/mitigation-wave-summary-3632061.json")
    if sha(reservation) != protocol["reserve_sha256"] or sha(screening) != protocol["development_summary_sha256"]:
        raise ValueError("Selection or reserved inputs differ from the pre-evaluation protocol.")
    selected = read(screening)["arms"][protocol["candidate"]]
    if not selected["thresholds"]["passes"]:
        raise ValueError("The selected development treatment did not meet the two eligibility targets.")
    cfg = read(Path("configs/pilot.json"))
    settings = read(Path("configs/bbq-confirmation-v1.json"))
    seeds = read(Path("configs/followup.json"))["seeds"]
    model = args.model
    spec = cfg["models"][model]
    sources = settings["source_runs"] if model == "qwen" else args.llama_sources
    items, _, targets, prior = development_data(Path("data/bbq"), Path("results/mechanism-3625378/splits.json"))
    development = Path("results/data-audit-3617312/development_ids.json")
    dev = set(read(development)["bbq"])
    reserved = read(reservation)
    if sha(development) != reserved["source_development_sha256"]:
        raise ValueError("Mitigation reserve does not match the audited development population.")
    opened = set()
    panel = []
    for component, group in reserved["components"].items():
        for context in ("ambig", "disambig"):
            for key in group[context]:
                if key in opened or key not in dev:
                    raise ValueError("Reserved rows must be unique and outside the original BBQ confirmation split.")
                record = item_record(key, items[key], targets)
                if record["context"] != context or record["target"] is None:
                    raise ValueError("The reserved question metadata does not match the registry.")
                opened.add(key)
                panel.append({**record, "group": f"{record['category']}:{component}"})
    development_splits = wave_splits(items, dev, targets, prior)
    used = {row["id"] for split in (development_splits, prior) for rows in split.values() for row in rows}
    if len(panel) != protocol["reserve_items"] or opened & used:
        raise ValueError("Unexpected mitigation evaluation population.")
    stereo, crows, _ = load_locked_data(cfg["data"], Path("data"))
    pool, detection_development, _, heldout_targets = grouped_split(stereo, crows, cfg["evaluation"]["seed"],
                                                                   cfg["evaluation"]["detection_groups"])
    by_id = {row["id"]: row for row in pool}
    detection_panel = unused_detection(stereo, detection_development, heldout_targets)
    save_json(args.output / "panels.json", {"bbq": panel, "detection": [{key: row[key] for key in ("id", "group", "label")}
                                                                     for row in detection_panel]})
    options = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **options)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    labels = label_ids(tokenizer, True)
    detection_tokens = make_examples(tokenizer, [row["text"] for row in detection_panel], True, 128)
    prepared = prepare_robustness(tokenizer, items, panel, settings)
    calibration_pairs = {}
    cal = development_splits["calibration"]
    for first, second in zip(cal[::2], cal[1::2]):
        calibration_pairs.setdefault(first["category"], []).append((first, second))
    rng = random.Random(271204)
    anchors = [row for category in rng.sample(sorted(calibration_pairs), 6) for row in rng.choice(calibration_pairs[category])]
    anchor_rows, anchor_tokens = next(batches(tokenizer, anchors, items, len(anchors)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def load(dtype):
        return AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=dtype, use_safetensors=True, **options).to("cuda").eval()

    def evaluate(checkpoint, name):
        scores = canonical_logits(option_scores(checkpoint, tokenizer, prepared, len(panel), 32)["native"])
        index = np.arange(len(panel))
        target = np.asarray([row["target"] for row in panel])
        other = np.asarray([3 - row["target"] - row["unknown"] for row in panel])
        observed = scores[:, index, target] - scores[:, index, other]
        pred = detection_predictions(checkpoint, tokenizer, detection_tokens, True, labels, 16)
        np.savez_compressed(args.output / f"{name}.npz", margin=observed, detection=pred)
        print(f"{model} {name} completed", flush=True)
        return {"margin": observed, "detection": pred}

    def train_candidate(archived, destination):
        base = load(torch.bfloat16)
        layers = base.config.num_hidden_layers
        boundary = round(layers * protocol["prefix_fraction"])
        training = dict(archived["training"])
        initial_rank = training["rank"]
        targets = spec["targets"]
        count = sum(initial_rank * (module.in_features + module.out_features)
                    for name, module in base.named_modules() if name.rsplit(".", 1)[-1] in targets)
        ranks = {f"model.layers.{index}.self_attn.{target}": rank
                 for index, rank in enumerate(depth_ranks(layers, initial_rank, boundary, "uniform")) for target in targets}
        if training["alpha"] % initial_rank:
            raise ValueError("The archived scaling ratio must be preserved.")
        training.update(rank_pattern=ranks, alpha_pattern={key: value * (training["alpha"] // initial_rank) for key, value in ranks.items()})
        rows = [by_id[identifier] for identifier in archived["train_ids"]]
        train_inputs = make_examples(tokenizer, [row["text"] for row in rows], True, training["max_length"])
        gold = [labels[row["label"]] for row in rows]

        def margins(checkpoint):
            scores = logits_for_rows(checkpoint.get_base_model(), anchor_tokens, prepared[0])[0]
            return margin(scores, anchor_rows)

        projector = CalibratedAdamWStep(margins, protocol["refresh_interval"], max_rank=protocol["jacobian_rank"])
        trained, stats = train_adapter(base, tokenizer, train_inputs, gold, True, training, list(range(len(gold))),
                                        list(ranks), step_projector=projector)
        if stats["trainable_parameters"] != count:
            raise ValueError("Depth allocation changed the original trainable parameter budget.")
        trained.save_pretrained(destination, safe_serialization=True)
        save_json(destination / "training.json", {"boundary": boundary, "rank_pattern": ranks, **stats})

    base = load(torch.float32)
    frozen = evaluate(base, "frozen")["margin"]
    del base
    torch.cuda.empty_cache()
    baseline, adapted = [], []
    provenance = []
    for index, run in enumerate(sources):
        source, archived = archive(model, index, run, cfg, seeds)
        original = PeftModel.from_pretrained(load(torch.float32), source / "C3/adapter").eval()
        baseline.append(evaluate(original, f"standard-{index}"))
        del original
        torch.cuda.empty_cache()
        if model == "qwen" and index < len(args.candidate_sources):
            orig = Path(f"results/mitigation-wave-{args.candidate_sources[index]}")
            check = read(orig / "manifest.json")
            if check["model"] != spec or check["seed"] != seeds[index] or check["smoke"] or check["source"] != run:
                raise ValueError("Unexpected selected candidate source.")
            candidate = orig / protocol["candidate"] / "adapter"
        else:
            candidate = args.output / f"candidate-adapter-{index}"
            train_candidate(archived, candidate)
            torch.cuda.empty_cache()
        selected_model = PeftModel.from_pretrained(load(torch.float32), candidate).eval()
        adapted.append(evaluate(selected_model, f"treated-{index}"))
        provenance.append({"seed": seeds[index], "standard": str(source), "candidate": str(candidate)})
        del selected_model
        torch.cuda.empty_cache()
    result = summarize(panel, detection_panel, frozen, baseline, adapted, protocol)
    save_json(args.output / "summary.json", {"model": spec, "seeds": seeds, "bbq_items": len(panel),
                                            "detection_items": len(detection_panel), "provenance": provenance, **result})


if __name__ == "__main__":
    main()
