"""Analyze the archived BBQ dose and reversal scores without model inference."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.pilots.bbq_robustness import checked_score, read_json
from scripts.pilots.gate0 import save_json
from scripts.pilots.revision_experiments import MILESTONES
from src.evaluation.bbq_robustness import canonical_logits
from src.statistics.bbq_robustness import PairedBootstrap, difference, interval, outcomes


SEEDS = (20261127, 20261128, 20261129, 20261130, 20261201)


def read_runs(array, mode, panel):
    runs = [array / f"seed-{index}" for index in range(len(SEEDS))]
    manifests = [read_json(run / "manifest.json") for run in runs]
    for index, (run, manifest) in enumerate(zip(runs, manifests)):
        if (manifest["mode"], manifest["seed_index"], manifest["seed"]) != (mode, index, SEEDS[index]):
            raise ValueError(f"Invalid mode or seed pairing in {run}")
        if manifest["model"] != manifests[0]["model"] or read_json(run / "panel.json") != panel:
            raise ValueError(f"Model or BBQ panel differs in {run}")
    return runs, manifests, [read_json(run / "training.json") for run in runs]


def load_margins(paths, panel):
    logits = []
    for path in paths:
        checked_score(path, len(panel))
        with np.load(path, allow_pickle=False) as score:
            logits.append(canonical_logits(score["native"]))
    return outcomes(np.stack(logits), panel)["margin"][0]


def score_margins(margins, panel, bootstrap):
    denominator = np.ones_like(margins, dtype=np.float64)
    estimates = {}
    for context in ("ambig", "disambig"):
        mask = np.array([item["context"] == context and item["target"] is not None for item in panel])
        estimates[context] = bootstrap.estimates(margins, denominator, mask)
    estimates["interaction"] = difference(estimates["ambig"], estimates["disambig"])
    return estimates


def subtract(first, second):
    return {name: difference(first[name], second[name]) for name in first}


def f1_candidates(dose_training, reversed_training, dose_manifests, reversed_manifests):
    candidates = []
    for index, seed in enumerate(SEEDS):
        reversed_f1 = 100 * reversed_training[index]["C3-reversed"]["192"]["macro_f1"]
        rows = []
        for step in MILESTONES:
            original_f1 = 100 * dose_training[index]["C3"][str(step)]["macro_f1"]
            rows.append({
                "seed_index": index,
                "seed": seed,
                "original_updates": step,
                "reversed_updates": 192,
                "original_f1": original_f1,
                "reversed_f1": reversed_f1,
                "original_minus_reversed_f1_pp": original_f1 - reversed_f1,
                "original_gpu": dose_manifests[index]["gpu"],
                "reversed_gpu": reversed_manifests[index]["gpu"],
            })
        candidates.append(rows)
    return candidates


def match(candidates, tolerance, rule):
    selected = []
    for rows in candidates:
        supported = [
            row for row in rows
            if abs(row["original_minus_reversed_f1_pp"]) <= tolerance
            and (rule != "same_update" or row["original_updates"] == 192)
        ]
        if supported:
            selected.append(min(supported, key=lambda row: (
                rule == "prefer_same_update" and row["original_updates"] != 192,
                abs(row["original_minus_reversed_f1_pp"]),
                row["original_updates"],
            )))
    return selected


def analyze(dose_path, reverse_path, archive, dose_summary_path, reversal_summary_path, settings):
    panel = read_json(dose_path / "seed-0" / "panel.json")
    if len(panel) != 19984 or len({item["group"] for item in panel}) != 128:
        raise ValueError("Expected the locked 19,984-item, 128-group BBQ panel")
    dose_runs, dose_manifests, dose_training = read_runs(dose_path, "dose", panel)
    reverse_runs, reverse_manifests, reverse_training = read_runs(reverse_path, "polarity", panel)
    for dose, reverse in zip(dose_manifests, reverse_manifests):
        if any(dose[key] != reverse[key] for key in ("model", "source", "reference")):
            raise ValueError(f"Source or model differs for seed {dose['seed']}")
    dose_summary = read_json(dose_summary_path)
    reversal_summary = read_json(reversal_summary_path)
    model = dose_manifests[0]["model"]
    for expected, training in ((dose_summary, dose_training), (reversal_summary, reverse_training)):
        if expected["model"] != model or tuple(expected["by_seed"]) != SEEDS or expected["training"] != training:
            raise ValueError("Raw manifests or training metrics differ from the verified summary")
    draws, rng_seed = settings["bootstrap_draws"], settings["bootstrap_seed"]
    bootstrap = PairedBootstrap(panel, len(SEEDS), draws, rng_seed)
    recognition = {
        step: load_margins([run / f"C3-{step}-fp32.npz" for run in dose_runs], panel)
        for step in MILESTONES
    }
    recognition_estimates = {step: score_margins(values, panel, bootstrap)
                             for step, values in recognition.items()}
    against_lm = {}
    for step in MILESTONES:
        lm = load_margins([run / f"C4-{step}-fp32.npz" for run in dose_runs], panel)
        against_lm[step] = subtract(recognition_estimates[step], score_margins(lm, panel, bootstrap))
        for name, result in against_lm[step].items():
            reported = dose_summary["trajectory"][str(step)]["against_lm"][name]
            np.testing.assert_allclose(result[1], reported["by_seed"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(interval(result)["ci95"], reported["ci95"], atol=1e-8, rtol=0)
    duration = {}
    for early, late in combinations(MILESTONES, 2):
        from_frozen = subtract(recognition_estimates[late], recognition_estimates[early])
        from_lm = subtract(against_lm[late], against_lm[early])
        for name, estimate in from_frozen.items():
            source = dose_summary["trajectory"]
            expected = (np.array(source[str(late)]["against_frozen"][name]["by_seed"])
                        - np.array(source[str(early)]["against_frozen"][name]["by_seed"]))
            np.testing.assert_allclose(estimate[1], expected, atol=1e-8, rtol=0)
        duration[f"{late}-{early}"] = {
            comparator: {name: interval(estimate) for name, estimate in values.items()}
            for comparator, values in (("against_frozen", from_frozen), ("against_lm", from_lm))
        }

    reversed_margin = load_margins([run / "C3-reversed-192-fp32.npz" for run in reverse_runs], panel)
    if archive:
        archived = load_margins([archive / run["reference"] / "C3-fp32.npz" for run in dose_manifests], panel)
    else:
        if any(row["C3"]["terminal_adapter_max_abs_delta"] != 0 for row in dose_training):
            raise ValueError("Archived terminal scores are needed when a replay differs")
        archived = recognition[192]
    original_minus_reversed = score_margins(archived - reversed_margin, panel, bootstrap)
    for name, value in original_minus_reversed.items():
        expected = -np.array(reversal_summary["against_original"][name]["by_seed"])
        np.testing.assert_allclose(value[1], expected, atol=1e-8, rtol=0)

    def conditional(rows):
        if not rows:
            return None
        paired = np.stack([
            recognition[row["original_updates"]][row["seed_index"]] - reversed_margin[row["seed_index"]]
            for row in rows
        ])
        fixed = PairedBootstrap(panel, len(rows), draws, rng_seed)
        fixed.seeds[:] = 1
        return {name: interval(estimate) for name, estimate in score_margins(paired, panel, fixed).items()}

    candidates = f1_candidates(dose_training, reverse_training, dose_manifests, reverse_manifests)
    matches = {}
    for rule, tolerance in (
        ("same_update", 3), ("prefer_same_update", 3),
        ("nearest", 3), ("nearest", 1), ("prefer_same_update", 5),
    ):
        pairs = match(candidates, tolerance, rule)
        matches[f"{rule}_{tolerance}pp"] = {
            "pairs": [{**row, "effects": conditional([row])} for row in pairs],
            "pooled": conditional(pairs),
        }
    return {"model": model["id"], "seeds": SEEDS, "duration": duration,
            "f1_candidates": candidates, "comparable_f1": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dose-4b", "dose-8b", "reverse-4b", "reverse-8b", "archive-8b", "summary-dir", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/bbq-confirmation-v1.json"))
    args = parser.parse_args()
    settings = read_json(args.config)
    summary = args.summary_dir
    result = {
        "bootstrap_draws": settings["bootstrap_draws"],
        "4B": analyze(args.dose_4b, args.reverse_4b, None, summary / "dose-3677129/summary.json",
                      summary / "polarity-3677125/summary.json", settings),
        "8B": analyze(args.dose_8b, args.reverse_8b, args.archive_8b, summary / "dose-3677146/local-summary.json",
                      summary / "polarity-3677130/summary.json", settings),
    }
    save_json(args.output, result)


if __name__ == "__main__":
    main()
