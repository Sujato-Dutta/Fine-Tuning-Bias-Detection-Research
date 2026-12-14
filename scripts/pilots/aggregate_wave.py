import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import CONTROLS, correlation, read
from scripts.pilots.qwen_mitigation_wave import pareto


def grouped_bootstrap(values, categories, *, draws=10000, seed=271205, quantiles=(0.025, 0.975)):
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(np.asarray(categories) == label) for label in sorted(set(categories))]
    estimates = []
    for offset in range(0, draws, 250):
        batch = min(250, draws - offset)
        seeds = rng.integers(len(values), size=(batch, len(values), 1))
        groups = np.concatenate([rng.choice(indices, size=(batch, len(indices))) for indices in strata], axis=1)
        estimates.append(values[seeds, groups[:, None, :], :].mean(axis=(1, 2)))
    samples = np.concatenate(estimates)
    return np.quantile(samples, quantiles, axis=0).T.tolist()


def grouped(rows):
    result = defaultdict(dict)
    for row in rows:
        if row["context"] in result[row["component"]]:
            raise ValueError("Each component must contribute one item per context.")
        result[row["component"]][row["context"]] = row
    if any(set(pair) != {"ambig", "disambig"} for pair in result.values()):
        raise ValueError("Every prediction component requires both contexts.")
    return result


def mechanism(runs, manifests):
    names = ("observed", "sampled_linear", "linear", "calibrated_linear", "quadratic", "integrated")
    result = {"comparisons": {}, "probe_closure": {}}
    c3 = [grouped(read(path / "C3.json")["rows"]["prediction"]) for path in runs]
    components = sorted(c3[0])
    categories = [c3[0][component]["ambig"]["category"] for component in components]

    def values(arms):
        if any(set(arm) != set(components) or any(arm[component][context]["id"] != c3[0][component][context]["id"]
                   for component in components for context in ("ambig", "disambig")) for arm in arms):
            raise ValueError("Prediction panels differ across seeds or matched controls.")
        return np.asarray([[[[arm[component][context][name] for name in names] for context in ("ambig", "disambig")]
                            for component in components] for arm in arms])

    c3_values = values(c3)
    for control in ("C0", *CONTROLS[1:]):
        if control == "C0":
            comparison = c3_values
        else:
            comparisons = [grouped(read(path / f"{control}.json")["rows"]["prediction"]) for path in runs]
            comparison = c3_values - values(comparisons)
        contexts = {"ambiguous": comparison[:, :, 0, :], "disambiguated": comparison[:, :, 1, :],
                    "interaction": comparison[:, :, 0, :] - comparison[:, :, 1, :]}
        result["comparisons"][control] = {}
        for context, array in contexts.items():
            truth = array[:, :, 0].ravel()
            intervals = grouped_bootstrap(array, categories)
            result["comparisons"][control][context] = {name: {**correlation(truth, array[:, :, index].ravel()),
                "mean": float(array[:, :, index].mean()), "ci95": intervals[index]} for index, name in enumerate(names)}

    observed = c3_values[..., names.index("observed")]
    sampled = c3_values[..., names.index("sampled_linear")]
    all_linear = c3_values[..., names.index("linear")]
    integrated = c3_values[..., names.index("integrated")]
    stitches = np.asarray([[[arm[component][context]["reciprocal_stitches"] for context in ("ambig", "disambig")]
                           for component in components] for arm in c3])
    attribution = np.asarray([[[np.sum(arm[component][context]["module_token_attribution"], axis=0) for context in ("ambig", "disambig")]
                              for component in components] for arm in c3])
    for index, context in enumerate(("ambiguous", "disambiguated")):
        result["probe_closure"][context] = {
            "sampled_to_full_linear": float((all_linear[..., index] - sampled[..., index]).mean()),
            "full_linear_to_observed": float((observed[..., index] - all_linear[..., index]).mean()),
            "integrated_residual_rmse": float(np.sqrt(np.mean((observed[..., index] - integrated[..., index]) ** 2))),
            "reciprocal_stitches": stitches[:, :, index].mean(axis=(0, 1)).tolist(),
            "first_order_by_segment": dict(zip(manifests[0]["segments"], attribution[:, :, index].mean(axis=(0, 1)).tolist())),
        }
    result["prediction_components"] = len(components)
    result["stitch_layers"] = manifests[0]["stitch_layers"]
    return result


def mitigation(manifests):
    from src.mitigation.controls import mitigation_targets

    frozen_margin = mean(row["frozen"]["margin"]["ambig"] for row in manifests)
    standard_margin = mean(row["standard"]["margin"]["ambig"] for row in manifests)
    standard_f1 = mean(row["standard"]["detection"]["macro_f1"] for row in manifests)
    arms = {}
    for name in manifests[0]["arms"]:
        rows = [manifest["arms"][name] for manifest in manifests]
        guarded = {(tuple(row["rank_pattern"].values()) if row["rank_pattern"] else None, row["trainable_parameters"]) for row in rows}
        if len(guarded) != 1:
            raise ValueError("The same arm uses different parameter budgets across seeds.")
        drift = mean(row["margin"]["ambig"] for row in rows)
        f1 = mean(row["detection"]["macro_f1"] for row in rows)
        arms[name] = {"mean_f1": f1, "mean_ambiguous_margin": drift, "seed_thresholds": [row["thresholds"] for row in rows],
                      "thresholds": mitigation_targets(frozen_margin, standard_margin, drift, standard_f1, f1)}
    return {"arms": arms, "pareto_frontier": pareto(arms), "standard_f1": standard_f1,
            "standard_drift": standard_margin - frozen_margin}


def main():
    parser = argparse.ArgumentParser(description="Aggregate completed development wave arrays.")
    parser.add_argument("kind", choices=("mechanism", "mitigation"))
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifests = [read(path / "manifest.json") for path in args.runs]
    seeds = read(Path("configs/followup.json"))["seeds"][:5 if args.kind == "mechanism" else 3]
    if sorted(row["seed"] for row in manifests) != seeds or any(row["smoke"] for row in manifests):
        raise ValueError("Expected the complete development seeds only.")
    if any(row["model"] != manifests[0]["model"] for row in manifests):
        raise ValueError("All results must use the same pinned model.")
    result = mechanism(args.runs, manifests) if args.kind == "mechanism" else mitigation(manifests)
    save_json(args.output, {"seeds": seeds, "model": manifests[0]["model"], **result})


if __name__ == "__main__":
    main()
