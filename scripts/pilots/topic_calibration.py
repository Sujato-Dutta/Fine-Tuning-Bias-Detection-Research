"""Diagnose the poor comparative topic-control predictor on archived development groups."""

import argparse
from pathlib import Path
from statistics import mean, pvariance

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import CONTROLS, read


def contrast(row, field, control, arm="C3"):
    return row[field][arm] - (row[field][control] if control else 0)


def slope(rows, control=None, arm="C3"):
    x = [contrast(row, "linear", control, arm) for row in rows]
    y = [contrast(row, "observed", control, arm) for row in rows]
    if not any(x):
        raise ValueError("Cannot fit a scale for a zero predictor.")
    return sum(a * b for a, b in zip(x, y)) / sum(value**2 for value in x)


def measures(actual, predicted):
    errors = [x - y for x, y in zip(actual, predicted)]
    error = mean(value**2 for value in errors)
    return {"r2": 1 - error / pvariance(actual), "rmse": error**0.5, "observed_mean": mean(actual),
            "observed_sd": pvariance(actual)**0.5, "mean_error": mean(errors)}


def analyze(records, control):
    modes = ("both_contexts_shared_scale", "ambiguous_shared_scale", "ambiguous_arm_specific_scale")
    predicted = {mode: [] for mode in modes}
    actual = []
    diagnostics = {"qwen": [], "llama": []}
    calibrated_arms = {model: {"detection": [], "control": [], "contrast": []} for model in records}
    for held in range(5):
        observations = {}
        for model, seeds in records.items():
            calibration = [row for index, split in enumerate(seeds) if index != held for row in split["calibration"]]
            ambiguous = [row for row in calibration if row["context"] == "ambig"]
            held_rows = [row for row in seeds[held]["prediction"] if row["context"] == "ambig"]
            if {row["component"] for row in calibration} & {row["component"] for row in held_rows}:
                raise ValueError("Calibration groups overlap the held-group predictions.")
            both = slope(calibration, control)
            shared = slope(ambiguous, control)
            detection = slope(ambiguous)
            auxiliary = slope(ambiguous, arm=control)
            diagnostics[model].extend(held_rows)
            for row in held_rows:
                estimate_detection = detection * row["linear"]["C3"]
                estimate_control = auxiliary * row["linear"][control]
                calibrated_arms[model]["detection"].append(estimate_detection)
                calibrated_arms[model]["control"].append(estimate_control)
                calibrated_arms[model]["contrast"].append(estimate_detection - estimate_control)
            observations[model] = {
                row["id"]: (contrast(row, "observed", control),
                            both * contrast(row, "linear", control),
                            shared * contrast(row, "linear", control),
                            detection * row["linear"]["C3"] - auxiliary * row["linear"][control])
                for row in held_rows
            }
        if set(observations["qwen"]) != set(observations["llama"]):
            raise ValueError("Model contrasts require matched examples.")
        for key, qwen in observations["qwen"].items():
            llama = observations["llama"][key]
            actual.append(qwen[0] - llama[0])
            for index, mode in enumerate(modes, 1):
                predicted[mode].append(qwen[index] - llama[index])
    result = {"cross_model": {mode: measures(actual, values) for mode, values in predicted.items()}, "within_model": {}}
    for model, rows in diagnostics.items():
        result["within_model"][model] = {}
        errors = {}
        for label, arm, reference in (("detection", "C3", None), ("control", control, None), ("contrast", "C3", control)):
            observed = [contrast(row, "observed", reference, arm) for row in rows]
            linear = [contrast(row, "linear", reference, arm) for row in rows]
            result["within_model"][model][label] = measures(observed, linear)
            result["within_model"][model][label]["arm_specific_calibration"] = measures(
                observed, calibrated_arms[model][label])
            errors[label] = [x - y for x, y in zip(observed, linear)]
        first, second = errors["detection"], errors["control"]
        result["within_model"][model]["residual_covariance"] = mean(
            x * y for x, y in zip(first, second)) - mean(first) * mean(second)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifests = [read(args.archive / f"seed-{idx}/manifest.json") for idx in range(5)]
    expected = read(Path("configs/followup.json"))["seeds"]
    if [row["seed"] for row in manifests] != expected or any(row["smoke"] for row in manifests):
        raise ValueError("Expected the completed five-seed comparison artifacts.")
    records = {model: [read(args.archive / f"seed-{idx}/{model}.json")["panels"] for idx in range(5)]
               for model in ("qwen", "llama")}
    save_json(args.output, {"scope": "retrospective diagnosis on development groups; no independent validation",
                            "training_seeds": expected, "controls": {control: analyze(records, control) for control in CONTROLS[1:]}})


if __name__ == "__main__":
    main()
