"""Summarize causal selectivity, stronger directions, and paired model/context contrasts."""

import argparse
from pathlib import Path

import numpy as np

from scripts.pilots.aggregate_wave import grouped_bootstrap
from scripts.pilots.confirm_mitigation import macro_f1_bootstrap
from scripts.pilots.final_wave_summary import estimate, grouped_cells, indexed
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read
from src.statistics.bbq_robustness import PairedBootstrap, difference, interval


def prepare(paths, model):
    rows = [read(path / "summary.json") for path in indexed(paths, "summary.json")]
    if any(row["model"] != model for row in rows):
        raise ValueError("Model identity differs from the selectivity registration.")
    panel, detection = rows[0]["prediction"], rows[0]["detection_panel"]
    if any(row["prediction"] != panel or row["detection_panel"] != detection for row in rows):
        raise ValueError("Selectivity results do not share identical evaluation panels.")
    scores = {arm: np.asarray([row["margins"][arm] for row in rows]) for arm in rows[0]["margins"]}
    protocol = read(Path("configs/causal-selectivity-20261205.json"))
    bootstrap = PairedBootstrap(detection, len(rows), protocol["bootstrap_draws"], 271244)
    gold = np.asarray([row["label"] for row in detection])
    f1 = {arm: macro_f1_bootstrap(bootstrap, [row["detection"][arm] for row in rows], gold)
          for arm in rows[0]["detection"]}
    return rows, scores, f1


def contrast(scores, f1, kind, name):
    selected = "selected_removed" if kind == "removal" else "selected_only"
    if name == "reference":
        labels = ["full" if kind == "removal" else "frozen"]
    elif name == "random":
        stem = "random_removed_" if kind == "removal" else "random_only_"
        labels = [key for key in scores if key.startswith(stem)]
        if len(labels) != 4:
            raise ValueError("Expected four rank- and energy-matched random draws.")
    else:
        labels = [f"{name}_{'removed' if kind == 'removal' else 'only'}"]
    baseline = np.mean([scores[arm] for arm in labels], axis=0)
    f1_reference = tuple(np.mean(part, axis=0) for part in zip(*(f1[arm] for arm in labels)))
    behavioral = baseline - scores[selected] if kind == "removal" else scores[selected] - baseline
    return behavioral, interval(difference(f1[selected], f1_reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", type=Path, nargs=5, required=True)
    parser.add_argument("--llama", type=Path, nargs=5, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepared = {model: prepare(getattr(args, model), model) for model in ("qwen", "llama")}
    qwen, llama = (prepared[model][0] for model in ("qwen", "llama"))
    if any(a["prediction"] != b["prediction"] or a["detection_panel"] != b["detection_panel"]
           or a["detection_fit_ids"] != b["detection_fit_ids"] for a, b in zip(qwen, llama)):
        raise ValueError("Direct model differences require matched seeds, training controls, and populations.")
    panel = qwen[0]["prediction"]
    cells = grouped_cells(panel, ("component", "context"))
    groups = sorted({row["component"] for row in panel})
    if any(len(cells[group, context]) != 1 for group in groups for context in ("ambig", "disambig")):
        raise ValueError("Expected one observation per paired question component and context.")
    indices = {context: [cells[group, context][0] for group in groups] for context in ("ambig", "disambig")}
    strata = [panel[index]["category"] for index in indices["ambig"]]
    protocol = read(Path("configs/causal-selectivity-20261205.json"))
    alpha = protocol["familywise_alpha"] / (2 * len(prepared))
    noninferiority = protocol["f1_noninferiority_margin"]

    def split(values):
        first, second = values[:, indices["ambig"]], values[:, indices["disambig"]]
        return {"ambiguous": estimate(first, groups, strata), "disambiguated": estimate(second, groups, strata),
                "ambiguous_minus_disambiguated": estimate(first - second, groups, strata)}

    result, values = {}, {}
    for model, (runs, scores, f1) in prepared.items():
        models = {"detection_f1": {arm: interval(metric) for arm, metric in f1.items()}, "interventions": {},
                  "restoration_f1_difference": interval(difference(f1["selected_restored"], f1["full"])),
                  "intact_minus_frozen": split(scores["full"] - scores["frozen"]),
                  "selected_removed_minus_frozen": split(scores["selected_removed"] - scores["frozen"]),
                  "restore_max_error": max(row["restore_max_error"] for row in runs)}
        values[model] = {}
        for kind in ("removal", "application"):
            models["interventions"][kind] = {}
            for name in ("reference", "random", "dominant", "detection_gradient"):
                array, f1_difference = contrast(scores, f1, kind, name)
                values[model][kind, name] = array
                models["interventions"][kind][name] = {"behavior": split(array), "detection_f1_difference": f1_difference}
        utility = difference(f1["selected_removed"], f1["full"])
        primary = values[model]["removal", "random"][:, indices["ambig"]]
        drift_lower = grouped_bootstrap(primary[:, :, None], strata, draws=protocol["bootstrap_draws"],
                                       seed=271239, quantiles=(alpha,))[0][0]
        f1_lower = float(np.quantile(utility[2], alpha))
        models["selectivity"] = {"adjusted_one_sided_alpha": alpha, "ambiguous_drift_reduction_vs_random_lower": drift_lower,
                                 "f1_difference_vs_intact_lower": f1_lower, "f1_noninferiority_margin": noninferiority,
                                 "supported": drift_lower > 0 and f1_lower > -noninferiority}
        result[model] = models

    direct = {f"{kind}_vs_{name}": split(values["qwen"][kind, name] - values["llama"][kind, name])
              for kind, name in values["qwen"]}
    save_json(args.output, {"models": result, "paired_qwen_minus_llama_raw_logits": direct,
                            "prediction_components": len(groups), "detection_items": len(qwen[0]["detection_panel"]),
                            "scope": "Paired development study. Primary removal selectivity is multiplicity-adjusted. "
                                     "Context, model, and active-control intervals are secondary."})


if __name__ == "__main__":
    main()
