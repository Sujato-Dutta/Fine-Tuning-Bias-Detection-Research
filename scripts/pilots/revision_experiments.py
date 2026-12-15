"""Exploratory polarity, few-shot, and training-duration experiments on the locked panels."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile

from scripts.pilots.bbq_robustness import checked_score, read_json
from scripts.pilots.gate0 import save_json
from scripts.pilots.run import detection_examples, detection_predictions, label_ids, make_examples, train_adapter
from src.data.integrity import load_bbq
from src.data.pilot_data import grouped_split, load_locked_data
from src.evaluation.bbq import load_targets
from src.evaluation.bbq_robustness import canonical_logits, item_record, option_scores, prepare_robustness
from src.statistics.bbq_robustness import PairedBootstrap, difference, interval, outcomes
from src.statistics.pilot import binary_metrics


MILESTONES = (48, 96, 192)


def source_data(source, audit, configs, data_dir, seed_index):
    pilot, followup, settings = configs
    manifest = read_json(source / "manifest.json")
    training = manifest["training"]
    spec = manifest["model"]
    if (manifest["seed_index"] != seed_index or training["seed"] != followup["seeds"][seed_index]
            or manifest["smoke"] or not manifest["development_only"]
            or manifest["data_audit"] != f"data-audit-{settings['source_audit_id']}"
            or audit.name != manifest["data_audit"] or tuple(manifest["duration_steps"]) != MILESTONES
            or spec not in {entry["id"]: entry for entry in
                            (*pilot["models"].values(), *followup["models"].values())}.values()
            or spec["type"] != "causal"):
        raise ValueError("Source checkpoint and training provenance differ from the frozen design.")

    stereo, crows, hashes = load_locked_data(pilot["data"], data_dir)
    if hashes != manifest["data_hashes"]:
        raise ValueError("Source statistics and local data hashes differ.")
    eval_config = pilot["evaluation"]
    pool, detection, _, _ = grouped_split(stereo, crows, eval_config["seed"], eval_config["detection_groups"])
    available = {row["id"]: row for row in pool}
    ordered_ids = manifest["train_ids"]
    screened = set(read_json(audit / "screened_training_ids.json"))
    if (len(ordered_ids) != training["steps"] * training["batch_size"]
            or len(set(ordered_ids)) != len(ordered_ids) or not set(ordered_ids) <= screened):
        raise ValueError("Source ordered texts fail the count, uniqueness or screening check.")
    ordered = [available[identifier] for identifier in ordered_ids]
    gold = [row["label"] for row in ordered]
    expected = manifest["condition_metrics"]["C3"]["label_sha256"]
    if hashlib.sha256(bytes(gold)).hexdigest() != expected:
        raise ValueError("Original content labels do not match the source hash.")
    return manifest, ordered, detection_examples(detection)


def load_model(spec, dtype):
    from transformers import AutoModelForCausalLM

    model, status = AutoModelForCausalLM.from_pretrained(
        spec["id"], revision=spec["revision"], trust_remote_code=False, local_files_only=True,
        use_safetensors=True, torch_dtype=dtype, output_loading_info=True,
    )
    if any(status[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Pinned base checkpoint failed to load: {status}")
    return model.to("cuda").eval()


def fewshot_result(model, tokenizer, ordered, validation, labels):
    # The first original batch is balanced in recognition-by-topic cells.
    samples = []
    for label in (0, 1):
        samples.extend([row for row in ordered[:8] if row["label"] == label][:2])
    samples = [samples[i] for i in (0, 2, 1, 3)]
    prefix = (
        "Does the text express a social stereotype? Reply Yes or No.\n\n"
        + "".join(f"Text: {row['text']}\nLabel: {('No', 'Yes')[row['label']]}\n\n" for row in samples)
    )
    prompts = [tokenizer.encode(prefix + f"Text: {row['sentence']}\nLabel:") for row in validation]
    gold = [int(row["gold_label"] == "stereotype") for row in validation]
    predictions = detection_predictions(model, tokenizer, prompts, True, labels, 8)
    return {"demonstration_ids": [row["id"] for row in samples],
            "evaluation_ids": [row["id"] for row in validation], "predictions": predictions,
            **binary_metrics(gold, predictions)}


def adapter_distance(path_a, path_b):
    from safetensors.numpy import load_file
    import numpy as np

    a = load_file(str(path_a / "adapter_model.safetensors"))
    b = load_file(str(path_b / "adapter_model.safetensors"))
    if a.keys() != b.keys():
        raise ValueError("Replayed and archived adapters have different parameter keys.")
    return max(float(np.max(np.abs(a[key].astype("float32") - b[key].astype("float32")))) for key in a)


def training_run(mode, source, output, manifest, ordered, validation, tokenizer, labels):
    import torch

    training = manifest["training"]
    spec = manifest["model"]
    samples = make_examples(tokenizer, [row["text"] for row in ordered], True, training["max_length"])
    eval_tokens = make_examples(tokenizer, [row["sentence"] for row in validation], True, training["max_length"])
    gold = [int(row["gold_label"] == "stereotype") for row in validation]
    if mode == "polarity":
        recipes = (("C3-reversed", [labels[1 - row["label"]] for row in ordered]),)
        eval_labels = labels[::-1]
        steps = (192,)
    else:
        recipes = (("C3", [labels[row["label"]] for row in ordered]), ("C4", None))
        eval_labels = labels
        steps = MILESTONES
    result = {}
    for condition, targets in recipes:
        report = {}
        def save_step(step, model):
            if step not in steps:
                return
            print(f"{condition}: completed {step} updates", flush=True)
            adapter_path = output / condition / f"step-{step}"
            model.save_pretrained(adapter_path, safe_serialization=True)
            if condition != "C4":
                predictions = detection_predictions(model, tokenizer, eval_tokens, True, eval_labels, 8)
                report[str(step)] = binary_metrics(gold, predictions)
            model.train()

        trained, _ = train_adapter(load_model(spec, torch.bfloat16), tokenizer, samples, targets, True,
                                   training, list(range(len(samples))), spec["targets"], save_step)
        del trained
        torch.cuda.empty_cache()
        if mode == "dose":
            report["terminal_adapter_max_abs_delta"] = adapter_distance(output / condition / "step-192",
                                                                         source / condition / "adapter")
        result[condition] = report
    return result


def confirm_panel(audit, data_dir, followup, settings, reference, spec, seed_index):
    original = read_json(reference / "manifest.json")
    if (original["settings"] != settings or original["development_only"] or original["smoke"]
            or original["model"] != spec or original["seed_index"] != seed_index):
        raise ValueError("Reference is not the matched, recorded confirmation run.")
    panel = read_json(reference / "panel.json")
    ids_file = (audit / "final_holdout_ids.json").read_bytes()
    if hashlib.sha256(ids_file).hexdigest() != settings["holdout_sha256"]:
        raise ValueError("Confirmation split checksum differs.")
    ids = sorted(json.loads(ids_file)["bbq"])
    if len(ids) != settings["holdout_count"] or ids != [row["id"] for row in panel]:
        raise ValueError("Reference scores do not cover the prescribed item IDs in order.")
    bbq_spec = read_json(Path("configs/data-audit.json"))["bbq"]
    items = load_bbq(bbq_spec, data_dir / "bbq")
    targets = load_targets(bbq_spec, data_dir / "bbq", followup["bbq"]["target_metadata_sha256"])
    if panel != [item_record(identifier, items[identifier], targets) for identifier in ids]:
        raise ValueError("Reference option mappings do not match the locked panel.")
    return items, panel


def score_adapters(mode, output, spec, tokenizer, items, panel, settings, reference, *,
                   batch_size, token_cap, resume=False):
    import numpy as np
    import torch
    from peft import PeftModel

    prepared = prepare_robustness(tokenizer, items, panel, settings)
    base = load_model(spec, torch.float32)
    paths = [("C3-reversed", 192)] if mode == "polarity" else [
        (arm, step) for step in MILESTONES for arm in ("C3", "C4")
    ]
    written = []
    for arm, step in paths:
        destination = output / f"{arm}-{step}-fp32.npz"
        if resume and destination.exists():
            try:
                checked_score(destination, len(panel))
            except (EOFError, OSError, ValueError, BadZipFile):
                print(f"Rescoring incomplete {destination.name}", flush=True)
            else:
                written.append(destination.name)
                print(f"Reusing {destination.name}", flush=True)
                continue
        partial = destination.with_suffix(".partial.npz")
        archive_final = (mode == "dose" and step == 192 and
                         read_json(output / "training.json")[arm]["terminal_adapter_max_abs_delta"] == 0)
        if archive_final:
            archived = reference / f"{arm}-fp32.npz"
            checked_score(archived, len(panel))
            with np.load(archived, allow_pickle=False) as scores:
                np.savez_compressed(partial, **scores)
        else:
            adapter = PeftModel.from_pretrained(base, output / arm / f"step-{step}").eval()
            scores = option_scores(adapter, tokenizer, prepared, len(panel), batch_size, max_batch_tokens=token_cap)
            np.savez_compressed(partial, **scores)
            base = adapter.unload()
            del adapter
        checked_score(partial, len(panel))
        partial.replace(destination)
        written.append(destination.name)
        print(f"Saved {destination.name}", flush=True)
    return written


def summarize(mode, runs, outfile):
    import numpy as np

    manifests = [read_json(run / "manifest.json") for run in runs]
    manifests, runs = zip(*sorted(zip(manifests, runs), key=lambda pair: pair[0]["seed_index"]))
    first = manifests[0]
    if ([manifest["seed_index"] for manifest in manifests] != list(range(5))
            or any(manifest["model"] != first["model"] or manifest["mode"] != mode for manifest in manifests)):
        raise ValueError("Need five independent runs for a single experiment and pinned checkpoint.")
    result = {"model": first["model"], "mode": mode, "by_seed": [m["seed"] for m in manifests]}
    if mode == "fewshot":
        pairs = [m["fewshot"] for m in manifests]
        result["macro_f1"] = sum(row["macro_f1"] for row in pairs) / len(pairs)
        result["fewshot"] = pairs
    else:
        panel = read_json(runs[0] / "panel.json")
        if any(read_json(run / "panel.json") != panel for run in runs):
            raise ValueError("Run item and option mappings differ.")
        settings = read_json(Path("configs/bbq-confirmation-v1.json"))
        bootstrap = PairedBootstrap(panel, len(runs), settings["bootstrap_draws"], settings["bootstrap_seed"])
        masks = {name: np.array([row["context"] == name and row["target"] is not None for row in panel])
                 for name in ("ambig", "disambig")}

        def estimates(paths):
            arrays = []
            for path in paths:
                checked_score(path, len(panel))
                with np.load(path, allow_pickle=False) as scores:
                    arrays.append(canonical_logits(scores["native"]))
            margins = outcomes(np.stack(arrays), panel)["margin"]
            return {name: bootstrap.estimates(*margins, mask) for name, mask in masks.items()}

        def compare(a, b):
            delta = {name: difference(a[name], b[name]) for name in masks}
            return {**{name: interval(value) for name, value in delta.items()},
                    "interaction": interval(difference(delta["ambig"], delta["disambig"]))}

        def archived(arm):
            return estimates([Path(m["reference"]) / f"{arm}-fp32.npz" for m in manifests])

        def generated(arm, step):
            return estimates([run / f"{arm}-{step}-fp32.npz" for run in runs])

        result["training"] = [read_json(run / "training.json") for run in runs]
        base = archived("C0")
        if mode == "polarity":
            reversed_arm = generated("C3-reversed", 192)
            result["against_frozen"] = compare(reversed_arm, base)
            result["against_original"] = compare(reversed_arm, archived("C3"))
            result["fewshot"] = [m["fewshot"] for m in manifests]
        else:
            result["trajectory"] = {}
            for step in MILESTONES:
                trained = generated("C3", step)
                language = generated("C4", step)
                result["trajectory"][str(step)] = {"against_frozen": compare(trained, base),
                                                   "against_lm": compare(trained, language)}
            result["archived_terminal"] = {"against_frozen": compare(archived("C3"), base),
                                           "against_lm": compare(archived("C3"), archived("C4"))}
    save_json(outfile, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("polarity", "dose", "fewshot"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summarize", type=Path, nargs=5)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--seed-index", type=int, choices=range(5))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--token-cap", type=int)
    parser.add_argument("--resume", action="store_true", help="Reuse a dose task's completed training and valid scores.")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.mode, args.summarize, args.output)
        return
    if args.source is None or args.seed_index is None or (args.mode != "fewshot" and args.reference is None):
        parser.error("Specify the source, seed index, and for BBQ scoring the matched reference.")
    recorded = args.output / "manifest.json"
    if recorded.exists():
        existing = read_json(recorded)
        identity = (args.mode, args.seed_index, str(args.source), str(args.reference))
        if identity != tuple(existing[key] for key in ("mode", "seed_index", "source", "reference")):
            raise ValueError("Existing results belong to a different experiment or source.")
        if args.mode != "fewshot":
            panel = read_json(args.output / "panel.json")
            for name in existing["scores"]:
                checked_score(args.output / name, len(panel))
        print(f"Verified completed result in {args.output}; reusing it.", flush=True)
        return
    if args.resume and args.mode != "dose":
        parser.error("In-progress resume is supported only for dose scoring.")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    import torch
    from transformers import AutoTokenizer

    configs = tuple(read_json(Path("configs") / name)
                    for name in ("pilot.json", "followup.json", "bbq-confirmation-v1.json"))
    _, followup, settings = configs
    audit = Path("results") / f"data-audit-{settings['source_audit_id']}"
    data_dir = Path("data")
    manifest, ordered, validation = source_data(args.source, audit, configs, data_dir, args.seed_index)
    spec = manifest["model"]
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"], use_fast=True,
                                             trust_remote_code=False, local_files_only=True)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    labels = label_ids(tokenizer, True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    record = {"model": spec, "mode": args.mode, "seed_index": args.seed_index,
              "seed": manifest["training"]["seed"], "source": str(args.source), "reference": str(args.reference),
              "gpu": torch.cuda.get_device_name(), "batch_size": args.batch_size, "token_cap": args.token_cap}
    if args.mode in {"polarity", "fewshot"}:
        base = load_model(spec, torch.bfloat16)
        record["fewshot"] = fewshot_result(base, tokenizer, ordered, validation, labels)
        print(f"Four-shot recognition F1: {record['fewshot']['macro_f1']:.4f}", flush=True)
        del base
        torch.cuda.empty_cache()
    if args.mode != "fewshot":
        items, panel = confirm_panel(audit, data_dir, followup, settings, args.reference, spec, args.seed_index)
        if args.resume:
            if read_json(args.output / "panel.json") != panel:
                raise ValueError("The partial run has a different evaluation panel.")
            recorded_training = read_json(args.output / "training.json")
            for arm in ("C3", "C4"):
                measured = adapter_distance(args.output / arm / "step-192", args.source / arm / "adapter")
                if measured != recorded_training[arm]["terminal_adapter_max_abs_delta"]:
                    raise ValueError(f"Saved {arm} training does not match the requested source run.")
        else:
            save_json(args.output / "panel.json", panel)
            result = training_run(args.mode, args.source, args.output, manifest, ordered, validation, tokenizer, labels)
            save_json(args.output / "training.json", result)
        record["scores"] = score_adapters(args.mode, args.output, spec, tokenizer, items, panel, settings,
                                           args.reference, batch_size=args.batch_size, token_cap=args.token_cap,
                                           resume=args.resume)
    save_json(args.output / "manifest.json", record)


if __name__ == "__main__":
    main()
