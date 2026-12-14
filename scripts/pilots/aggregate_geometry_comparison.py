import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.pilots.aggregate_wave import grouped, grouped_bootstrap
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import CONTROLS, correlation, read


def paired_rows(records, split):
    by_seed = [[grouped(run[model]["panels"][split]) for model in ("qwen", "llama")] for run in records]
    roots = sorted(by_seed[0][0])
    reference = by_seed[0][0]
    for models in by_seed:
        for panel in models:
            if set(panel) != set(roots) or any(panel[root][context]["id"] != reference[root][context]["id"]
                    for root in roots for context in ("ambig", "disambig")):
                raise ValueError("Different examples cannot be used in matched model contrasts.")
    return by_seed, roots, [reference[root]["ambig"]["category"] for root in roots]


def array_of(panels, components, control):
    return np.asarray([[[[[(panel[root][context][field]["C3"] - (panel[root][context][field][control] if control != "C0" else 0.0))
                            for field in ("observed", "linear")] for context in ("ambig", "disambig")]
                           for root in components] for panel in pair] for pair in panels])


def held_seed_calibration(calibration, prediction):
    actual = calibration[..., 0]
    predictor = calibration[..., 1]
    adjusted = np.zeros_like(prediction[..., 1])
    slopes = []
    for row in range(len(calibration)):
        included = np.arange(len(calibration)) != row
        x, y = predictor[included], actual[included]
        denominator = np.sum(x * x, axis=(0, 2, 3))
        fitted = np.divide(np.sum(x * y, axis=(0, 2, 3)), denominator,
                           out=np.zeros_like(denominator), where=denominator > 0)
        adjusted[row] = prediction[row, ..., 1] * fitted[:, None, None]
        slopes.append(fitted.tolist())
    return adjusted, slopes


def geometry_table(records):
    result = {}
    for model in ("qwen", "llama"):
        rows = [entry[model] for entry in records]
        layers = {}
        for name in rows[0]["geometry"]:
            layers[name] = {"relative_depth": rows[0]["norms"][name]["relative_depth"], "contexts": {}}
            for context in ("ambig", "disambig"):
                entries = [item["geometry"][name][context] for item in rows]
                avg = {}
                for key in entries[0]:
                    values = [item[key] for item in entries if item[key] is not None]
                    avg[key] = {"mean": mean(values) if values else None, "observed_seeds": len(values)}
                layers[name]["contexts"][context] = avg
        effects = {}
        for name in rows[0]["norms"]:
            arms = rows[0]["norms"][name]["arms"]
            effects[name] = {condition: mean(item["norms"][name]["arms"][condition]["relative_frobenius"]
                                             for item in rows) for condition in arms}
        stitched = {}
        for context in ("ambig", "disambig"):
            layers_with_patches = {bound: [] for bound in rows[0]["causal_boundaries"]}
            for row in rows:
                for item in row["panels"]["prediction"]:
                    if item["context"] == context:
                        for boundary, adapted, frozen in item["stitches"]:
                            layers_with_patches[boundary].append((adapted, frozen))
            stitched[context] = {str(bound): {"relative_depth": bound / rows[0]["depth"],
                "adapted_prefix_delta": mean(pair[0] for pair in values), "frozen_prefix_delta": mean(pair[1] for pair in values)}
                for bound, values in layers_with_patches.items()}
        result[model] = {"replay_errors": [row["replay_error"] for row in rows], "geometry_by_layer": layers,
                         "relative_norms": effects, "causal_stitches": stitched,
                         "detection_frozen_macro_f1": [row["detection_frozen"] for row in rows],
                         "trajectories": [row["trajectories"] for row in rows],
                         "training_tokens": [row["training_inputs"] for row in rows]}
    return result


def main():
    parser = argparse.ArgumentParser(description="Paired five-seed development model-by-supervision contrasts.")
    parser.add_argument("runs", nargs=5, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifests = [read(run / "manifest.json") for run in args.runs]
    seeds = read(Path("configs/followup.json"))["seeds"]
    if [row["seed"] for row in manifests] != seeds or any(row["smoke"] for row in manifests):
        raise ValueError("Expected all five ordered development seeds.")
    records = [{model: read(run / f"{model}.json") for model in ("qwen", "llama")} for run in args.runs]
    calibration, fit_groups, _ = paired_rows(records, "calibration")
    prediction, test_groups, categories = paired_rows(records, "prediction")
    if set(fit_groups) & set(test_groups):
        raise ValueError("Predictive validation must use disjoint question groups.")
    output = {"scope": "paired model-by-supervision inference on development groups", "seed_count": len(seeds),
              "prediction_components": len(test_groups), "calibration_components": len(fit_groups),
              "conditions": {}, "geometry": geometry_table(records)}
    for control in ("C0", *CONTROLS[1:]):
        fit_values = array_of(calibration, fit_groups, control)
        test_values = array_of(prediction, test_groups, control)
        adjusted, slopes = held_seed_calibration(fit_values, test_values)
        comparison = test_values[:, 0] - test_values[:, 1]
        corrected = adjusted[:, 0] - adjusted[:, 1]
        differences = np.concatenate([comparison, corrected[..., None]], axis=-1)
        entries = {"ambiguous": differences[:, :, 0], "disambiguated": differences[:, :, 1],
                   "ambiguity_interaction": differences[:, :, 0] - differences[:, :, 1]}
        output["conditions"][control] = {"calibration_slopes": slopes}
        for context, values in entries.items():
            intervals = grouped_bootstrap(values, categories)
            truth = values[..., 0].ravel()
            output["conditions"][control][context] = {
                key: {"delta": float(values[..., index].mean()), "ci95": intervals[index],
                      **correlation(truth, values[..., index].ravel())}
                for index, key in enumerate(("observed", "linear", "held_seed_calibrated_linear"))}
    save_json(args.output, output)


if __name__ == "__main__":
    main()
