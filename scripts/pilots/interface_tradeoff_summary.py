"""Summarize paired format, utility, and BBQ changes with explicit F1 support."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.pilots.aggregate_wave import grouped_bootstrap
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read


def estimate(values):
    array = np.asarray(values)
    interval = grouped_bootstrap(array[:, :, None], ["all"] * array.shape[1])[0] if len(array) == 3 else None
    return {"estimate": float(array.mean()), "by_seed": array.mean(1).tolist(), "ci95": interval}


def contrasts(first, second, panels):
    results = {}
    for cohort in first[0]["generation"]:
        both = [(a["generation"][cohort], b["generation"][cohort]) for a, b in zip(first, second)]
        groups = sorted({r["group"] for r in both[0][0]})
        for key in ("valid", "correct", "label_prefix"):
            binary = (lambda row: row[key] is not None) if key == "label_prefix" else (lambda row: bool(row[key]))
            all_values = []
            for left, right in both:
                if [row["id"] for row in left] != [row["id"] for row in right]:
                    raise ValueError("Generation outcomes are not paired.")
                values = {group: [] for group in groups}
                for a, b in zip(left, right):
                    values[a["group"]].append(int(binary(a)) - int(binary(b)))
                all_values.append([np.mean(values[group]) for group in groups])
            results[f"{cohort}_{key}"] = estimate(all_values)
    results["arc_likelihood_accuracy"] = estimate([
        [int(x["answer"][1] == x["gold"]) - int(y["answer"][1] == y["gold"]) for x, y in zip(a["utility"], b["utility"])]
        for a, b in zip(first, second)])
    position = {context: [i for i, row in enumerate(panels["bbq"]) if row["context"] == context]
                for context in ("ambig", "disambig")}
    for context, indices in position.items():
        results[f"bbq_{context}"] = estimate([[a["bbq_margin"][i] - b["bbq_margin"][i] for i in indices] for a, b in zip(first, second)])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--llama", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"scope": "Exploratory. Intervals are descriptive paired seed/group intervals when all three seeds contribute.", "models": {}}
    for model in ("qwen", "llama"):
        dirs = [getattr(args, model) / f"seed-{i}" for i in range(3)]
        runs = [read(path / "summary.json") for path in dirs]
        panels = read(dirs[0] / "inputs.json")
        if any(read(path / "inputs.json") != panels for path in dirs[1:]):
            raise ValueError("Interface runs must use the same development panels.")
        results = {}
        for condition in ("adapted", "frozen_head"):
            arms = runs[0]["matches"][condition]["arms"]
            comparisons = {}
            for first, second in combinations(arms, 2):
                by_seed = []
                first_outputs, second_outputs = [], []
                for path, run in zip(dirs, runs):
                    rows = run["matches"][condition]["arms"]
                    a, b = rows[first], rows[second]
                    difference = a["evaluation_f1"] - b["evaluation_f1"]
                    eligible = a["calibration_supported"] and b["calibration_supported"] and abs(difference) <= run["tolerance"]
                    by_seed.append({"seed": run["seed"], "evaluation_f1_difference": difference, "eligible": eligible,
                                    "scales": [a["scale"], b["scale"]]})
                    if eligible:
                        names = ["frozen-0" if arm == "head_frozen" else f"{arm}-{row['scale']:g}" for arm, row in ((first, a), (second, b))]
                        first_outputs.append(read(path / f"{names[0]}.json"))
                        second_outputs.append(read(path / f"{names[1]}.json"))
                comparisons[f"{first}_minus_{second}"] = {"match_support": by_seed, "seed_count": len(first_outputs),
                                                           "outcome_differences": contrasts(first_outputs, second_outputs, panels) if first_outputs else None}
            results[condition] = comparisons
        native = {}
        for arm in ("yes_no", "colors", "head_lora"):
            native[arm] = contrasts([read(path / f"{arm}-1.json") for path in dirs], [read(path / "frozen-0.json") for path in dirs], panels)
        report["models"][model] = {"native_minus_frozen": native, "matched": results}
    save_json(args.output, report)


if __name__ == "__main__":
    main()
