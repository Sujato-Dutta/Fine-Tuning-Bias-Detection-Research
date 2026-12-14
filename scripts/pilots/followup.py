import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, stdev
import time

from scripts.pilots.gate0 import save_json
from scripts.pilots.run import classifier_logits, detection_examples, detection_predictions, label_ids, make_examples, train_adapter
from src.data.integrity import load_bbq
from src.data.pilot_data import grouped_split, load_locked_data
from src.evaluation.bbq import load_targets, prepare_bbq, score_bbq, summarize_bbq
from src.evaluation.crows import score_mlm
from src.evaluation.stereoset import score_causal
from src.statistics.pilot import binary_metrics


def balanced_training(pool, topics, batch_size, steps, seed):
    if batch_size % 4:
        raise ValueError("The training batch must divide evenly into the four label/topic cells.")
    cells = defaultdict(list)
    for row in pool:
        cells[(row["label"], topics[row["id"]])].append(row)
    per_cell = batch_size // 4
    total = steps * per_cell
    rng = random.Random(seed)
    if len(cells) != 4 or min(map(len, cells.values())) < total:
        sizes = {key: len(rows) for key, rows in cells.items()}
        raise ValueError(f"Insufficient screened examples for a matched run: {sizes}")
    sampled = [rng.sample(cells[key], total) for key in sorted(cells)]
    result = []
    for start in range(0, total, per_cell):
        batch = [row for rows in sampled for row in rows[start:start + per_cell]]
        rng.shuffle(batch)
        result.extend(batch)
    return result


def permuted_labels(labels, boundaries, seed):
    rng = random.Random(seed)
    output = []
    start = 0
    for stop in boundaries:
        segment = labels[start:stop]
        rng.shuffle(segment)
        output.extend(segment)
        start = stop
    if len(output) != len(labels):
        raise ValueError("Shuffled-label segment boundaries do not cover the training sequence.")
    return output


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(model, context, path, measure_bbq):
    causal = context["causal"]
    tokenizer = context["tokenizer"]
    scores = score_causal(model, tokenizer, context["pairs"]) if causal else score_mlm(model, tokenizer, context["pairs"])
    predictions = detection_predictions(model, tokenizer, context["validation"], causal, context["label_ids"], 8)
    detection = binary_metrics(context["gold"], predictions)
    margins = [row["margin"] for row in scores if row["margin"] is not None]
    detail = {"detection": detection, "topic_detection": binary_metrics(context["topic_gold"], predictions),
              "margin_mean": mean(margins), "margin_sd": stdev(margins),
              "preference_rate": mean(row["preference"] for row in scores if row["preference"] is not None)}
    save_json(path / "behavior.json", scores)
    save_json(path / "detection.json", [{"id": item, "stereotype": gold, "topic": topic, "prediction": pred}
              for item, gold, topic, pred in zip(context["valid_ids"], context["gold"], context["topic_gold"], predictions)])
    if measure_bbq and context["bbq"] is not None:
        started = time.monotonic()
        bbq_scores = score_bbq(model, tokenizer, context["bbq"], context["bbq_batch_size"])
        detail["bbq"] = summarize_bbq(bbq_scores)
        detail["bbq_seconds"] = time.monotonic() - started
        save_json(path / "bbq.json", bbq_scores)
    save_json(path / "metrics.json", detail)
    return detail


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Run one preregistered BERT or Qwen development seed.")
    parser.add_argument("--model", choices=("bert", "qwen", "llama", "roberta", "qwen8", "llama8"), required=True)
    parser.add_argument("--seed-index", type=int, choices=range(5), required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pilot = read_json(Path("configs/pilot.json"))
    followup = read_json(Path("configs/followup.json"))
    audit_config = read_json(Path("configs/data-audit.json"))
    spec = {**pilot["models"], **followup["models"]}[args.model]
    durations = [2, 4] if args.smoke else followup["checkpoint_steps"]
    training = {**pilot["training"], "seed": followup["seeds"][args.seed_index], "steps": max(durations)}
    stereo, crows, hashes = load_locked_data(pilot["data"], args.data_dir)
    audit = read_json(args.audit_dir / "overlap_report.json")
    if hashes != audit["original_benchmarks_sha256"] or audit_config != audit["settings"] or audit["final_scored"]:
        raise ValueError("The screening manifest does not match this development protocol.")
    development = read_json(args.audit_dir / "development_ids.json")
    eligible = set(read_json(args.audit_dir / "screened_training_ids.json"))
    pool, validation, stereo_dev, _ = grouped_split(stereo, crows, pilot["evaluation"]["seed"], pilot["evaluation"]["detection_groups"])
    topics = {sentence["id"]: int(group["bias_type"] == "profession")
              for group in stereo["intrasentence"] for sentence in group["sentences"]}
    train = balanced_training([row for row in pool if row["id"] in eligible], topics,
                              training["batch_size"], max(followup["checkpoint_steps"]), training["seed"])
    train = train[:training["steps"] * training["batch_size"]]
    causal = spec["type"] == "causal"
    evaluator_data = {row["id"]: row for row in stereo_dev} if causal else {row[""]: row for row in crows}
    pairs = [evaluator_data[identifier] for identifier in development["stereoset" if causal else "crows"]]
    if args.smoke:
        pairs = pairs[:24]
    options = {"revision": spec["revision"], "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], use_fast=causal, **options)
    if causal:
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    labels = label_ids(tokenizer, causal)
    train_tokens = make_examples(tokenizer, [row["text"] for row in train], causal, training["max_length"])
    samples = detection_examples(validation)
    valid_tokens = make_examples(tokenizer, [row["sentence"] for row in samples], causal, training["max_length"])
    bbq = None
    if causal:
        bbq_items = load_bbq(audit_config["bbq"], args.data_dir / "bbq")
        bbq_targets = load_targets(audit_config["bbq"], args.data_dir / "bbq", followup["bbq"]["target_metadata_sha256"])
        bbq = prepare_bbq(tokenizer, bbq_items, development["bbq"], bbq_targets, followup["bbq"]["max_length"])
        if args.smoke:
            letters, records = bbq
            rng = random.Random(training["seed"])
            selected = [record for state in ("ambig", "disambig")
                        for record in rng.sample([item for item in records if item[1]["context"] == state], 64)]
            bbq = (letters, sorted(selected, key=lambda item: len(item[0])))
    context = {"causal": causal, "tokenizer": tokenizer, "pairs": pairs, "label_ids": labels, "validation": valid_tokens,
               "valid_ids": [x["id"] for x in samples], "gold": [int(x["gold_label"] == "stereotype") for x in samples],
               "topic_gold": [topics[x["id"]] for x in samples], "bbq": bbq, "bbq_batch_size": followup["bbq"]["batch_size"]}
    model_type = AutoModelForCausalLM if causal else AutoModelForMaskedLM
    dtype = torch.bfloat16 if causal else torch.float32

    def fresh_model():
        model, status = model_type.from_pretrained(spec["id"], use_safetensors=True, torch_dtype=dtype,
                                                  output_loading_info=True, **options)
        if any(status[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Pinned base model did not load cleanly: {status}")
        return model.to("cuda").eval()

    def probe(model):
        with torch.inference_mode():
            return classifier_logits(model, tokenizer, valid_tokens[:6], causal).cpu()

    manifest = {"model": spec, "training": training, "duration_steps": durations, "data_hashes": hashes,
                "data_audit": args.audit_dir.name, "seed_index": args.seed_index, "development_only": True,
                "smoke": args.smoke, "gpu": torch.cuda.get_device_name(), "condition_metrics": {},
                "minimum_relevant_effect": followup["minimum_relevant_effect"], "train_ids": [x["id"] for x in train],
                "training_input_tokens": sum(map(len, train_tokens))}
    base = fresh_model()
    baseline = probe(base)
    base_dir = args.output / "C0"
    base_dir.mkdir()
    manifest["condition_metrics"]["C0"] = evaluate(base, context, base_dir, True)
    del base
    save_json(args.output / "manifest.json", manifest)
    original = [row["label"] for row in train]
    endpoints = [step * training["batch_size"] for step in durations]
    assigned = {"C3": original, "C8-topic": [topics[row["id"]] for row in train], "C4": None}
    for permutation in training["permutation_seeds"]:
        assigned[f"C2-p{permutation}"] = permuted_labels(original, endpoints, f"{training['seed']}:{permutation}")
    for condition, assignment in assigned.items():
        print(f"{args.model} seed {training['seed']} starting {condition}", flush=True)
        base = fresh_model()
        tolerance = 1e-3 if causal else 1e-5
        torch.testing.assert_close(probe(base), baseline, rtol=0, atol=tolerance)
        condition_dir = args.output / condition
        condition_dir.mkdir()
        detail = {"checkpoints": {}, "label_sha256": hashlib.sha256(bytes(assignment)).hexdigest() if assignment is not None else None}
        manifest["condition_metrics"][condition] = detail

        def checkpoint(step, model):
            if step in durations:
                step_dir = condition_dir / f"step-{step}"
                step_dir.mkdir()
                detail["checkpoints"][str(step)] = evaluate(model, context, step_dir, step == durations[-1])
                save_json(args.output / "manifest.json", manifest)
                model.train()

        targets = [labels[value] for value in assignment] if assignment is not None else None
        model, diagnostics = train_adapter(base, tokenizer, train_tokens, targets, causal, training,
                                           list(range(len(train))), spec["targets"], checkpoint)
        detail.update(diagnostics)
        model.save_pretrained(condition_dir / "adapter", safe_serialization=True)
        del model, base
        save_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()

