import argparse
import hashlib
import json
from pathlib import Path
import time

from scripts.pilots.gate0 import save_json
from scripts.pilots.run import label_ids, make_examples, train_adapter
from src.data.integrity import load_bbq
from src.data.pilot_data import grouped_split, load_locked_data
from src.evaluation.bbq import load_targets
from src.evaluation.bbq_robustness import ORDERS, item_record, make_panel, option_scores, prepare_robustness


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_score(path, panel_size):
    import numpy as np

    shapes = {"native": (len(ORDERS), panel_size, 3), "fp32_head": (len(ORDERS), panel_size, 3),
              "native_null": (3,), "fp32_head_null": (3,)}
    with np.load(path, allow_pickle=False) as scores:
        if set(scores.files) != set(shapes):
            raise ValueError(f"Unexpected score keys in {path}.")
        for key, shape in shapes.items():
            if scores[key].shape != shape or scores[key].dtype != np.float32 or not np.isfinite(scores[key]).all():
                raise ValueError(f"Invalid {key} scores in {path}.")


def replay_training(load_model, tokenizer, root, config, source, panel, prepared, settings, output):
    import numpy as np
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    stereo, crows, _ = load_locked_data(config["data"], root / "data")
    eval_settings = config["evaluation"]
    pool, _, _, _ = grouped_split(stereo, crows, eval_settings["seed"], eval_settings["detection_groups"])
    rows = {row["id"]: row for row in pool}
    selected = [rows[identifier] for identifier in source["train_ids"]]
    training = source["training"]
    tokens = make_examples(tokenizer, [row["text"] for row in selected], True, training["max_length"])
    choices = label_ids(tokenizer, True)
    labels = [choices[row["label"]] for row in selected]
    original = source["condition_metrics"]["C3"]["checkpoints"]
    steps = {int(step) for step in original}

    def checkpoint(step, adapter):
        if step in steps:
            scores = option_scores(adapter, tokenizer, prepared, len(panel), settings["batch_size"])
            np.savez_compressed(output / f"trajectory-{step}.npz", **scores)
            adapter.train()

    model, _ = train_adapter(load_model(torch.bfloat16), tokenizer, tokens, labels, True, training,
                             list(range(len(tokens))), source["model"]["targets"], checkpoint)
    actual = get_peft_model_state_dict(model)
    expected = load_file(str(Path(source["adapter_root"]) / "C3/adapter/adapter_model.safetensors"))
    if actual.keys() != expected.keys():
        raise ValueError("Replayed adapter does not have the archived adapter's parameter keys.")
    max_delta = max((actual[key].detach().cpu().float() - value.float()).abs().max().item() for key, value in expected.items())
    del actual, expected, model
    return {"final_adapter_max_abs_delta": max_delta, "exact_archived_final_adapter": max_delta == 0.0,
            "detection_by_step": {step: entry["detection"]["macro_f1"] for step, entry in original.items()}}


def main():
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Development-only BBQ answer-order and precision robustness.")
    parser.add_argument("--seed-index", type=int, choices=range(5), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--replication-model", choices=("llama", "llama8", "qwen8"))
    parser.add_argument("--source-job", type=int)
    parser.add_argument("--serial-source", action="store_true")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--bf16-batch-size", type=int)
    parser.add_argument("--frozen-precision", choices=("bf16", "fp32"))
    parser.add_argument("--frozen-shard", nargs=2, type=int, metavar=("INDEX", "COUNT"))
    parser.add_argument("--max-batch-tokens", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--frozen-only", action="store_true")
    group.add_argument("--frozen-from", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.confirmation:
        parser.error("The confirmation run always scores every reserved item.")
    if (args.replication_model is None) != (args.source_job is None) or (args.replication_model and not args.confirmation):
        parser.error("Replication requires confirmation mode and an exact source training job ID.")
    if args.serial_source and args.replication_model not in ("qwen8", "llama8"):
        parser.error("The seed-specific serial source layout is reserved for 8B recovery.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("Scoring batch size must be positive.")
    if (args.frozen_only or args.frozen_from or args.resume or args.max_batch_tokens or args.bf16_batch_size) and args.replication_model not in ("qwen8", "llama8"):
        parser.error("Split and resumed scoring are reserved for frozen 8B replication.")
    if args.bf16_batch_size is not None and args.bf16_batch_size < 1:
        parser.error("BF16 scoring batch size must be positive.")
    if (args.frozen_precision or args.frozen_shard) and not args.frozen_only:
        parser.error("Precision and shard selection are only available for frozen-model scoring.")
    if args.frozen_shard:
        index, count = args.frozen_shard
        if args.frozen_precision != "fp32" or not 2 <= count <= 8 or not 0 <= index < count or args.resume:
            parser.error("Split full-FP32 scoring into 2–8 fresh, numbered frozen shards.")
    root = Path.cwd()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    preset = read_json(root / "configs/pilot.json")
    followup = read_json(root / "configs/followup.json")
    settings_file = "bbq-confirmation-v1.json" if args.confirmation else "bbq-robustness.json"
    settings = read_json(root / "configs" / settings_file)
    if args.max_batch_tokens is not None and args.max_batch_tokens < settings["max_length"]:
        parser.error("The runtime token budget must fit one maximum-length prompt.")
    data_settings = read_json(root / "configs/data-audit.json")["bbq"]
    model_name = args.replication_model or "qwen"
    source_dir = (root / "results" / f"replication-{args.source_job}" / model_name if args.replication_model
                  else root / "results" / f"followup-{settings['source_runs'][args.seed_index]}" / model_name)
    source_run = source_dir.parent.name
    if args.serial_source:
        source_dir /= f"seed-{args.seed_index}"
    source = read_json(source_dir / "manifest.json")
    spec = {**preset["models"], **followup["models"]}[model_name]
    if (source["model"] != spec or source["training"]["seed"] != followup["seeds"][args.seed_index]
            or not source["development_only"] or source["smoke"]
            or source["data_audit"] != f"data-audit-{settings['source_audit_id']}"):
        raise ValueError("Source run does not match the frozen development setup.")
    audit = root / "results" / f"data-audit-{settings['source_audit_id']}"
    development_ids = read_json(audit / "development_ids.json")["bbq"]
    data_dir = root / "data/bbq"
    items = load_bbq(data_settings, data_dir)
    targets = load_targets(data_settings, data_dir, followup["bbq"]["target_metadata_sha256"])
    if args.confirmation:
        manifest_bytes = (audit / "final_holdout_ids.json").read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != settings["holdout_sha256"]:
            raise ValueError("Reserved BBQ split checksum differs from the frozen protocol.")
        chosen = json.loads(manifest_bytes)["bbq"]
        if len(chosen) != settings["holdout_count"] or len(set(chosen)) != len(chosen) or set(chosen).intersection(development_ids):
            raise ValueError("Reserved BBQ split has incorrect size, duplicates, or development overlap.")
        panel = [item_record(identifier, items[identifier], targets) for identifier in sorted(chosen)]
    else:
        panel = make_panel(items, development_ids, targets, settings, args.smoke)
        if not panel or not set(record["id"] for record in panel) <= set(development_ids):
            raise ValueError("BBQ panel must be nonempty and drawn from the development split.")
    if (args.output / "panel.json").exists():
        if read_json(args.output / "panel.json") != panel:
            raise ValueError("The resumed run has a different evaluation panel.")
    else:
        save_json(args.output / "panel.json", panel)
    options = {"revision": spec["revision"], "trust_remote_code": False, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **options)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    prepared = prepare_robustness(tokenizer, items, panel, settings)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def load_model(dtype):
        model, status = AutoModelForCausalLM.from_pretrained(spec["id"], use_safetensors=True, torch_dtype=dtype,
                                                             output_loading_info=True, **options)
        if any(status[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Pinned checkpoint failed to load: {status}")
        return model.to("cuda").eval()

    score_batch = args.batch_size or settings["batch_size"]
    metadata = {"source_seed": source["training"]["seed"], "seed_index": args.seed_index, "model": spec,
                "source_job": source_run, "orders": ORDERS, "settings": settings,
                "smoke": args.smoke, "development_only": not args.confirmation, "panel_size": len(panel),
                "gpu": torch.cuda.get_device_name(), "runtime_batch_size": score_batch, "conditions": {}}
    if args.frozen_only or args.frozen_from or args.resume:
        metadata["split_scoring"] = {"frozen_only": args.frozen_only,
                                     "frozen_from": str(args.frozen_from) if args.frozen_from else None,
                                     "max_batch_tokens": args.max_batch_tokens,
                                     "bf16_batch_size": args.bf16_batch_size or score_batch}
    if args.frozen_precision:
        metadata["frozen_part"] = {"precision": args.frozen_precision, "shard": args.frozen_shard}
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        previous = read_json(manifest_path)
        if any(previous.get(key) != value for key, value in metadata.items() if key not in ("conditions", "orders")) or previous["orders"] != [list(order) for order in ORDERS]:
            raise ValueError("Resumed scoring requires identical provenance and runtime settings.")
        metadata["conditions"] = previous["conditions"]
    if args.frozen_from:
        import shutil

        cached = read_json(args.frozen_from / "manifest.json")
        comparable = ("model", "settings", "development_only", "panel_size", "runtime_batch_size")
        if (any(cached.get(key) != metadata[key] for key in comparable) or
                cached.get("split_scoring", {}).get("max_batch_tokens") != args.max_batch_tokens or
                cached.get("split_scoring", {}).get("bf16_batch_size") != (args.bf16_batch_size or score_batch) or
                "A100" not in metadata["gpu"] or "A100" not in cached["gpu"] or
                cached["orders"] != [list(order) for order in ORDERS] or
                read_json(args.frozen_from / "panel.json") != panel or
                set(cached["conditions"].get("C0", {})) != {"bf16", "fp32"}):
            raise ValueError("Frozen score cache does not match this scoring run.")
        for name in ("bf16", "fp32"):
            cached_path = args.frozen_from / f"C0-{name}.npz"
            checked_score(cached_path, len(panel))
            temporary = args.output / f"C0-{name}.tmp"
            shutil.copyfile(cached_path, temporary)
            temporary.replace(args.output / f"C0-{name}.npz")
        metadata["conditions"]["C0"] = cached["conditions"]["C0"]
    save_json(args.output / "manifest.json", metadata)
    conditions = ["C0"] if args.frozen_only else ["C0", "C3"] if args.smoke else settings["conditions"]
    for condition in conditions:
        for name, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
            if args.frozen_precision and args.frozen_precision != name:
                continue
            destination = args.output / f"{condition}-{name}.npz"
            if name in metadata["conditions"].get(condition, {}):
                checked_score(destination, len(panel))
                continue
            started = time.monotonic()
            base = load_model(dtype)
            model = base if condition == "C0" else PeftModel.from_pretrained(base, source_dir / condition / "adapter").eval()
            batch = (args.bf16_batch_size or score_batch) if name == "bf16" else score_batch
            budget = None if name == "bf16" else args.max_batch_tokens
            scores = option_scores(model, tokenizer, prepared, len(panel), batch,
                                   max_batch_tokens=budget, shard=args.frozen_shard)
            if not all(np.isfinite(array).all() for array in scores.values()):
                raise RuntimeError(f"Non-finite option scores for {condition}/{name}")
            temporary = destination.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **scores)
            temporary.replace(destination)
            del model, base
            metadata["conditions"].setdefault(condition, {})[name] = time.monotonic() - started
            split = "reserved" if args.confirmation else "development"
            print(f"Completed {condition}/{name} on {len(panel)} {split} items", flush=True)
            save_json(args.output / "manifest.json", metadata)
    if not args.smoke and not args.confirmation:
        source["adapter_root"] = str(source_dir)
        metadata["trajectory"] = replay_training(load_model, tokenizer, root, preset, source, panel, prepared, settings, args.output)
        save_json(args.output / "manifest.json", metadata)


if __name__ == "__main__":
    main()

