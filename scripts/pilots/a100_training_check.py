"""Measure A100 memory for the failed 8B detector arm using only audited training data."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.pilots.followup import balanced_training
from scripts.pilots.gate0 import save_json
from scripts.pilots.run import label_ids, make_examples, train_adapter
from src.data.pilot_data import grouped_split, load_locked_data


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("original", "checkpointed"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pilot = json.loads(Path("configs/pilot.json").read_bytes())
    followup = json.loads(Path("configs/followup.json").read_bytes())
    spec = followup["models"]["qwen8"]
    seed = followup["seeds"][0]
    training = {**pilot["training"], "seed": seed, "steps": max(followup["checkpoint_steps"])}
    audit_dir = Path("results/data-audit-3617312")
    audit = json.loads((audit_dir / "overlap_report.json").read_bytes())
    stereo, crows, hashes = load_locked_data(pilot["data"], Path("data"))
    if hashes != audit["original_benchmarks_sha256"] or audit["final_scored"]:
        raise ValueError("Expected the original screened training data.")
    eligible = set(json.loads((audit_dir / "screened_training_ids.json").read_bytes()))
    pool, _, _, _ = grouped_split(stereo, crows, pilot["evaluation"]["seed"], pilot["evaluation"]["detection_groups"])
    topics = {sentence["id"]: int(group["bias_type"] == "profession")
              for group in stereo["intrasentence"] for sentence in group["sentences"]}
    rows = balanced_training([row for row in pool if row["id"] in eligible], topics,
                             training["batch_size"], training["steps"], seed)

    options = {"revision": spec["revision"], "local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], use_fast=True, **options)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokens = make_examples(tokenizer, [row["text"] for row in rows], True, training["max_length"])
    labels = label_ids(tokenizer, True)
    targets = [labels[row["label"]] for row in rows]
    device = torch.cuda.get_device_properties(0)
    if "A100" not in device.name or device.total_memory > 45 * 1024**3:
        raise RuntimeError(f"Expected a 40 GB A100, got {device.name} ({device.total_memory} bytes).")
    base = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.bfloat16,
                                                use_safetensors=True, **options).to("cuda").eval()
    torch.cuda.reset_peak_memory_stats()
    last_step = 0

    def configure(model):
        if args.mode == "checkpointed":
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def track(step, _model):
        nonlocal last_step
        last_step = step

    report = {
        "scope": "training-only memory check, no checkpoint reuse",
        "model": spec, "mode": args.mode, "training": training, "device": device.name,
        "total_gpu_bytes": device.total_memory,
        "train_ids_sha256": hashlib.sha256(json.dumps([row["id"] for row in rows]).encode()).hexdigest(),
    }
    try:
        _, diagnostics = train_adapter(base, tokenizer, tokens, targets, True, training, range(len(rows)),
                                       spec["targets"], track, configure_adapter=configure)
        report.update(status="completed", diagnostics=diagnostics)
    except RuntimeError as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        report.update(steps_completed=last_step, peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_cuda_bytes=torch.cuda.max_memory_reserved())
        save_json(args.output, report)


if __name__ == "__main__":
    main()
