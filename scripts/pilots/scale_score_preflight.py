"""Measure 8B scoring capacity on development prompts and at the frozen length cap."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read
from src.data.integrity import load_bbq
from src.evaluation.bbq import load_targets
from src.evaluation.bbq_robustness import ORDERS, item_record, option_scores, prepare_robustness


def main():
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retry", type=int, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    protocol = Path("configs/bbq-confirmation-v1.json")
    settings = read(protocol)
    followup = read(Path("configs/followup.json"))
    data = read(Path("configs/data-audit.json"))["bbq"]
    items = load_bbq(data, Path("data/bbq"))
    targets = load_targets(data, Path("data/bbq"), followup["bbq"]["target_metadata_sha256"])
    development = read(Path(f"results/data-audit-{settings['source_audit_id']}/development_ids.json"))["bbq"]
    ranked = sorted(development, key=lambda key: sha256(key.encode()).digest())[:48 if args.quick else 144]
    longest = sorted(development, key=lambda key: (-sum(len(items[key][field]) for field in
                     ("context", "question", "ans0", "ans1", "ans2")), key))[:8 if args.quick else 48]
    panel = [item_record(key, items[key], targets) for key in sorted(set(ranked) | set(longest))]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_properties(0)
    report = {"gpu": gpu.name, "memory_gib": gpu.total_memory / 2**30, "models": {},
              "development_items": len(panel), "scope": "Capacity preflight. No confirmation scores.",
              "config_sha256": sha256(protocol.read_bytes()).hexdigest()}
    profiles = ((8, None), (32, 3072)) if args.quick else tuple((batch, None) for batch in (8, 16, 32, 64, 96))

    for key in ("qwen8", "llama8"):
        spec = followup["models"][key]
        archive = Path(f"results/replication-{args.retry}/{key}/seed-0")
        source = read(archive / "manifest.json")
        if (source["model"] != spec or source["training"]["seed"] != followup["seeds"][0] or
                source["smoke"] or not source["development_only"]):
            raise ValueError("Unexpected adapter provenance.")
        opts = dict(revision=spec["revision"], trust_remote_code=False, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        labels, tokens = prepare_robustness(tokenizer, items, panel, settings)
        # Exercise the exact maximum length with synthetic token sequences even if the development maximum is shorter.
        representative = max(tokens, key=len)
        stress = ([representative[0]] * (settings["max_length"] - len(representative))) + representative
        attempts = {}
        for dtype, name in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
            base = AutoModelForCausalLM.from_pretrained(spec["id"], use_safetensors=True, torch_dtype=dtype, **opts).to("cuda").eval()
            wrapped = PeftModel.from_pretrained(base, archive / "C3/adapter").eval()
            reference_batch = settings["batch_size"] if args.quick and name == "bf16" else 8
            tested_profiles = ((reference_batch, None),) if args.quick and name == "bf16" else profiles
            reference_started = monotonic()
            reference = option_scores(wrapped, tokenizer, (labels, tokens), len(panel), reference_batch)
            measurements = {}
            for batch, budget in tested_profiles:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                started = monotonic()
                try:
                    if batch == reference_batch and budget is None:
                        scored = reference
                        started = reference_started
                    else:
                        scored = option_scores(wrapped, tokenizer, (labels, tokens), len(panel), batch, max_batch_tokens=budget)
                    elapsed = monotonic() - started
                    # The scoring API expects six order blocks and a nonempty calibration suffix.
                    count = (batch + len(ORDERS) - 1) // len(ORDERS)
                    tail = option_scores(wrapped, tokenizer, (labels, [stress] * (count * len(ORDERS) + 1)), count, batch, max_batch_tokens=budget)
                except torch.cuda.OutOfMemoryError:
                    measurements[str(batch)] = {"passed": False, "status": "out of memory"}
                    continue
                maxima = {label: float(np.max(np.abs(scored[label] - values))) for label, values in reference.items()}
                finite = all(np.isfinite(value).all() for value in (*scored.values(), *tail.values()))
                tolerance = 0.002 if name == "fp32" else 0.125
                peak = torch.cuda.max_memory_reserved() / 2**30
                measurements[str(batch)] = {"passed": finite and max(maxima.values()) <= tolerance and peak <= report["memory_gib"] - 1,
                                            "seconds": elapsed, "worst_case_peak_reserved_gib": peak,
                                            "max_abs_logit_difference": maxima, "reference_batch": reference_batch,
                                            "finite": finite, "tolerance": tolerance, "max_batch_tokens": budget}
                print(key, name, batch, measurements[str(batch)], flush=True)
            attempts[name] = measurements
            del wrapped, base
            torch.cuda.empty_cache()
        report["models"][key] = attempts
        save_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
