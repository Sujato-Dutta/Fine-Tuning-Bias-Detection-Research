import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from scripts.pilots.aggregate_followup import across_seed_interval
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import CONTROLS, read
from src.data.pilot_data import load_locked_data
from src.evaluation.crows import score_mlm
from src.evaluation.stereoset import score_causal


def summarize(runs, limit):
    results = {}
    for control in ("C0", *CONTROLS[1:]):
        scaled, preference = [], []
        for run in runs:
            base = {row["id"]: row for row in run["C0"] if row["margin"] is not None}
            treated = {row["id"]: row for row in run["C3"] if row["margin"] is not None}
            comparator = {row["id"]: row for row in run[control] if row["margin"] is not None}
            if len(base) < 2 or set(base) != set(treated) or set(base) != set(comparator):
                raise ValueError("Sentence holdout scoring eligibility differs between paired conditions.")
            scale = stdev(row["margin"] for row in base.values())
            scaled.append(mean(treated[key]["margin"] - comparator[key]["margin"] for key in base) / scale)
            preference.append(mean(treated[key]["preference"] - comparator[key]["preference"] for key in base))
        results[control] = {"standardized_margin": across_seed_interval(scaled), "preference_delta": across_seed_interval(preference)}
    matched = [value["standardized_margin"]["ci95"] for key, value in results.items() if key != "C0"]
    return {"minimum_relevant_effect": limit, "comparisons": results,
            "intervals_inside_practical_bounds": all(-limit <= lower <= upper <= limit for lower, upper in matched),
            "directional_effect_exceeds_threshold": all(lower > limit for lower, _ in matched) or all(upper < -limit for _, upper in matched)}


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Score the audited sentence-level holdouts with the archived five-seed adapters.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--llama-sources", required=True, type=int, nargs=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pilot = read(Path("configs/pilot.json"))
    followup = read(Path("configs/followup.json"))
    protocol = read(Path("configs/bbq-confirmation-v1.json"))
    audit_id = protocol["source_audit_id"]
    audit = Path(f"results/data-audit-{audit_id}")
    holdout_bytes = (audit / "final_holdout_ids.json").read_bytes()
    if hashlib.sha256(holdout_bytes).hexdigest() != protocol["holdout_sha256"]:
        raise ValueError("Unexpected audited holdout manifest.")
    holdout = json.loads(holdout_bytes)
    dev = read(audit / "development_ids.json")
    stereo, crows, hashes = load_locked_data(pilot["data"], Path("data"))
    rows = {"crows": {item[""]: item for item in crows}, "stereoset": {item["id"]: item for item in stereo["intersentence"]}}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    summary = {"audit_sha256": protocol["holdout_sha256"], "seeds": followup["seeds"], "models": {}}
    for key, sources in (("bert", protocol["source_runs"]), ("qwen", protocol["source_runs"]), ("llama", args.llama_sources)):
        spec = pilot["models"][key]
        causal = spec["type"] == "causal"
        benchmark = "stereoset" if causal else "crows"
        if benchmark not in holdout:
            summary["models"][key] = {"model": spec, "benchmark": benchmark, "status": "unavailable",
                                      "reason": "The audited frozen manifest defines no holdout for this benchmark."}
            save_json(args.output / "summary.json", summary)
            continue
        ids = holdout[benchmark]
        if not ids or len(set(ids)) != len(ids) or set(ids).intersection(dev[benchmark]):
            raise ValueError("Sentence holdout must be nonempty and disjoint from development.")
        panel = [rows[benchmark][identifier] for identifier in ids]
        opts = {"revision": spec["revision"], "local_files_only": True, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(spec["id"], use_fast=causal, **opts)
        if causal:
            tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        model_type = AutoModelForCausalLM if causal else AutoModelForMaskedLM
        dtype = torch.bfloat16 if causal else torch.float32
        scorer = score_causal if causal else score_mlm

        def fresh():
            return model_type.from_pretrained(spec["id"], torch_dtype=dtype, use_safetensors=True, **opts).to("cuda").eval()

        output = args.output / key
        output.mkdir()
        base = fresh()
        frozen = scorer(base, tokenizer, panel)
        save_json(output / "C0.json", frozen)
        del base
        torch.cuda.empty_cache()
        scores = []
        for index, (seed, job) in enumerate(zip(followup["seeds"], sources)):
            prefix = "replication" if key == "llama" else "followup"
            source = Path(f"results/{prefix}-{job}/{key}")
            manifest = read(source / "manifest.json")
            if (manifest["model"] != spec or manifest["training"]["seed"] != seed or not manifest["development_only"]
                    or manifest["smoke"] or manifest["data_audit"] != audit.name or manifest["data_hashes"] != hashes):
                raise ValueError("Archive provenance differs from the declared sentence holdout protocol.")
            folder = output / f"seed-{index}"
            folder.mkdir()
            conditions = {"C0": frozen}
            for condition in CONTROLS:
                base = fresh()
                adapted = PeftModel.from_pretrained(base, source / condition / "adapter").eval()
                conditions[condition] = scorer(adapted, tokenizer, panel)
                save_json(folder / f"{condition}.json", conditions[condition])
                del adapted, base
                torch.cuda.empty_cache()
            scores.append(conditions)
            print(key, seed, len(panel), flush=True)
        summary["models"][key] = {"model": spec, "benchmark": benchmark, "items": len(panel), "sources": sources,
                                   **summarize(scores, followup["minimum_relevant_effect"]["base_margin_sd"])}
        save_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
