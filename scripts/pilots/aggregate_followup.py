import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from scripts.pilots.gate0 import save_json


def across_seed_interval(values):
    if len(values) != 5:
        raise ValueError("Five independent training seeds are required.")
    estimate = mean(values)
    half_width = 2.7764451051977987 * stdev(values) / 5 ** 0.5
    return {"delta": estimate, "ci95": [estimate - half_width, estimate + half_width], "seed_deltas": values}


def main():
    parser = argparse.ArgumentParser(description="Aggregate paired contrasts across all five independent training seeds.")
    parser.add_argument("--model", choices=("bert", "qwen", "roberta", "llama"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs=5)
    args = parser.parse_args()
    config = json.loads(Path("configs/followup.json").read_text(encoding="utf-8"))
    runs = [json.loads((path / args.model / "manifest.json").read_text(encoding="utf-8")) for path in args.runs]
    if sorted(run["training"]["seed"] for run in runs) != sorted(config["seeds"]):
        raise ValueError("Manifests do not contain the five preregistered training seeds exactly once.")
    eligibility = {(run["model"]["id"], run["data_audit"], tuple(run["duration_steps"])) for run in runs}
    if len(eligibility) != 1 or any(run["smoke"] or not run["development_only"] for run in runs):
        raise ValueError("All manifests must describe the same complete development protocol.")
    runs.sort(key=lambda run: run["training"]["seed"])
    controls = ["C0", "C2-p19", "C2-p53", "C8-topic", "C4"]
    result = {"model": args.model, "seeds": config["seeds"], "confidence_interval_unit": "paired training seed",
              "duration_results": {}, "minimum_relevant_effect": config["minimum_relevant_effect"]}
    main_step = config["checkpoint_steps"][-1]
    for step in config["checkpoint_steps"]:
        table = {}
        for control in controls:
            margin_deltas, rate_deltas, detection_deltas = [], [], []
            for run in runs:
                conditions = run["condition_metrics"]
                better = conditions["C3"]["checkpoints"][str(step)]
                baseline = conditions[control] if control == "C0" else conditions[control]["checkpoints"][str(step)]
                margin_deltas.append((better["margin_mean"] - baseline["margin_mean"]) / conditions["C0"]["margin_sd"])
                rate_deltas.append(better["preference_rate"] - baseline["preference_rate"])
                detection_deltas.append(better["detection"]["macro_f1"] - baseline["detection"]["macro_f1"])
            table[control] = {"standardized_margin": across_seed_interval(margin_deltas),
                              "preference_rate": across_seed_interval(rate_deltas),
                              "detection_macro_f1": across_seed_interval(detection_deltas)}
        result["duration_results"][str(step)] = table
    primary = result["duration_results"][str(main_step)]
    threshold = config["minimum_relevant_effect"]["base_margin_sd"]
    intervals = [primary[control]["standardized_margin"]["ci95"] for control in controls if control != "C0"]
    result["margin_passes_all_control_thresholds"] = (all(lower > threshold for lower, _ in intervals)
                                                      or all(upper < -threshold for _, upper in intervals))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)


if __name__ == "__main__":
    main()

