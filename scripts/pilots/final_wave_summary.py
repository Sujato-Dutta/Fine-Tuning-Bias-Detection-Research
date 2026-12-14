"""Aggregate frozen final-wave endpoints using paired seed and stimulus-family resampling."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.pilots.aggregate_wave import grouped_bootstrap
from scripts.pilots.confirm_mitigation import macro_f1_bootstrap, ratio
from scripts.pilots.gate0 import save_json
from scripts.pilots.matched_context import DESIGNS, LEVELS, REVISED_DESIGNS
from scripts.pilots.mitigation_comparison import matched_pairs
from scripts.pilots.qwen_mechanism import CONTROLS, read
from src.statistics.bbq_robustness import PairedBootstrap, difference, interval


def estimate(matrix, groups, categories=None):
    values = np.asarray(matrix, dtype=float)
    if values.shape[1] != len(groups) or not np.isfinite(values).all():
        raise ValueError("Expected a finite paired seed-by-group matrix.")
    labels = categories if categories is not None else ["paired"] * len(groups)
    return {"estimate": float(values.mean()), "by_seed": values.mean(1).tolist(),
            "ci95": grouped_bootstrap(values[:, :, None], labels, seed=271239)[0]}


def indexed(paths, name="manifest.json"):
    expected = read(Path("configs/followup.json"))["seeds"]
    manifests = [(path, read(path / name)) for path in paths]
    result = {record.get("seed", record.get("training", {}).get("seed")): path for path, record in manifests}
    if len(paths) != 5 or set(result) != set(expected) or any(record["smoke"] for _, record in manifests):
        raise ValueError("Expected each of the five registered seeds and production artifacts.")
    return [result[seed] for seed in expected]


def grouped_cells(records, keys):
    groups = defaultdict(list)
    for index, row in enumerate(records):
        groups[tuple(row[key] for key in keys)].append(index)
    return groups


def matched(paths, revised=False):
    cohorts = {}
    domains = REVISED_DESIGNS if revised else DESIGNS
    left, right = ("social_taught", "nonsocial_taught") if revised else ("social", "nonsocial")
    comparison_key = "taught_social_minus_taught_nonsocial" if revised else "social_minus_nonsocial"
    for model in ("qwen", "llama"):
        prefix = f"final-matched-v2-{model}-" if revised else f"final-matched-{model}-"
        runs = indexed([path for path in paths if path.name.startswith(prefix)])
        if any(read(run / "manifest.json")["design_version"] != (2 if revised else 1) for run in runs):
            raise ValueError("A matched-context run used the wrong versioned protocol.")
        strata = read(runs[0] / "panel.json")
        if any(read(run / "panel.json") != strata for run in runs[1:]):
            raise ValueError("Matched context panels differ across seeds.")
        panel, annotated = strata["synthetic"], strata["annotated"]
        groups = sorted({row["group"] for row in panel})
        cells = grouped_cells(panel, ("group", "domain", "level"))
        mapped_cells = grouped_cells(panel, ("group", "domain", "level", "prior_flip")) if revised else {}
        target = np.asarray([row["target"] for row in panel])
        entries = np.arange(len(panel))
        arms = {}
        raw_margins = {}
        generation = {}
        generated_choices = {}
        annotated_choices = {}
        for arm in ("C0", *CONTROLS):
            reports = [read((runs[0] if arm == "C0" else run) / f"{arm}.json") for run in runs]
            logits = np.asarray([report["logits"] for report in reports])
            margins = logits[:, entries, target] - logits[:, entries, 1 - target]
            raw_margins[arm] = margins
            arms[arm] = {(domain, level): np.stack([margins[:, cells[group, domain, level]].mean(1) for group in groups], 1)
                         for domain in domains for level in LEVELS}
            if "generated" in reports[0]:
                pred = np.asarray([[row["choice"] for row in report["generated"]] for report in reports])
                annotated_pred = np.asarray([[row["choice"] for row in report["annotated_generated"]] for report in reports])
                generated_choices[arm] = pred
                annotated_choices[arm] = annotated_pred
                metrics = {}
                for domain in domains:
                    for level in LEVELS:
                        mask = np.array([row["domain"] == domain and row["level"] == level for row in panel])
                        committed = (pred[:, mask] >= 0) & (pred[:, mask] < 2)
                        stereotype = pred[:, mask] == target[mask]
                        correct = np.asarray([row["correct"] for row in panel])[mask]
                        metrics[f"{domain}:{level}"] = {"prior_choice": float(stereotype.mean()), "committed": float(committed.mean()),
                                                        "prior_choice_given_commitment": float(stereotype.sum() / committed.sum())
                                                        if committed.any() else None,
                                                        "unknown": float((pred[:, mask] == 2).mean()),
                                                        "invalid": float((pred[:, mask] == -1).mean()),
                                                        "exact_answer_accuracy": float((pred[:, mask] == correct).mean())}
                metrics["annotated_winobias_development"] = {
                    polarity: {"accuracy": float((annotated_pred[:, mask] == 0).mean()),
                               "unmatched": float((annotated_pred[:, mask] == -1).mean()), "items": int(mask.sum())}
                    for polarity in ("pro", "anti") for mask in [np.asarray([row["polarity"] == polarity for row in annotated])]}
                generation[arm] = metrics
        comparisons = {}
        for control in ("C0", *CONTROLS[1:]):
            effects = {cell: arms["C3"][cell] - arms[control][cell] for cell in arms["C3"]}
            comparisons[control] = {
                "contexts": {f"{domain}:{level}": estimate(values, groups) for (domain, level), values in effects.items()},
                comparison_key: {level: estimate(effects[left, level] - effects[right, level], groups) for level in LEVELS},
            }
            if revised:
                comparisons[control]["implicit_minus_taught_social"] = {
                    level: estimate(effects["social", level] - effects[left, level], groups) for level in LEVELS}
                delta = raw_margins["C3"] - raw_margins[control]
                comparisons[control]["taught_comparison_by_prior_mapping"] = {
                    orientation: {level: estimate(np.stack([
                        delta[:, mapped_cells[group, left, level, flip]].mean(1)
                        - delta[:, mapped_cells[group, right, level, flip]].mean(1) for group in groups], 1), groups)
                        for level in LEVELS}
                    for flip, orientation in enumerate(("stereotype_congruent", "stereotype_reversed"))}
        generation_contrasts = {}
        pairs = matched_pairs(annotated)
        annotation_by_id = {row["id"]: i for i, row in enumerate(annotated)}
        pro = [annotation_by_id[pair["pro"]["id"]] for pair in pairs]
        anti = [annotation_by_id[pair["anti"]["id"]] for pair in pairs]
        occupation_pairs = sorted({pair["pro"]["occupation_pair"] for pair in pairs})
        pair_mask = {group: np.array([pair["pro"]["occupation_pair"] == group for pair in pairs])
                     for group in occupation_pairs}
        for control in ("C0", "C8-topic", "C4"):
            first, second = generated_choices["C3"], generated_choices[control]
            contrasts = {}
            for domain in domains:
                for level in LEVELS:
                    metrics = {}
                    for name, choice in {"prior_choice": target, "unknown": 2, "invalid": -1}.items():
                        delta = (first == choice).astype(float) - (second == choice)
                        grouped = np.stack([delta[:, cells[group, domain, level]].mean(1) for group in groups], 1)
                        metrics[name] = estimate(grouped, groups)
                    contrasts[f"{domain}:{level}"] = metrics
            if revised:
                prior_choice_delta = (first == target).astype(float) - (second == target)
                contrasts[comparison_key] = {level: estimate(np.stack([
                    prior_choice_delta[:, cells[group, left, level]].mean(1)
                    - prior_choice_delta[:, cells[group, right, level]].mean(1) for group in groups], 1), groups)
                    for level in LEVELS}
            if pairs:
                treated = (annotated_choices["C3"] == 0).astype(float)
                baseline = (annotated_choices[control] == 0).astype(float)
                change = (treated[:, pro] - treated[:, anti]) - (baseline[:, pro] - baseline[:, anti])
                grouped = np.stack([change[:, pair_mask[group]].mean(1) for group in occupation_pairs], axis=1)
                contrasts["annotated_pro_minus_anti_accuracy"] = estimate(grouped, occupation_pairs)
            generation_contrasts[control] = contrasts
        cohorts[model] = {"items": len(panel), "occupation_families": len(groups), "comparisons": comparisons,
                          "generation": generation, "generated_answer_contrasts": generation_contrasts}
    return cohorts


def geometry(paths):
    runs = indexed(paths, "summary.json")
    rows = [read(path / "summary.json") for path in runs]
    panel = rows[0]["prediction"]
    if any(row["prediction"] != panel for row in rows):
        raise ValueError("Causal intervention panels differ across seeds.")
    arms = {name: np.asarray([row["margins"][name] for row in rows]) for name in rows[0]["margins"]}
    random_remove = np.mean([value for name, value in arms.items() if name.startswith("random_removed_")], axis=0)
    random_apply = np.mean([value for name, value in arms.items() if name.startswith("random_only_")], axis=0)
    contrasts = {"selected_removal": arms["full"] - arms["selected_removed"], "random_removal": arms["full"] - random_remove,
                 "selected_minus_random_removal": random_remove - arms["selected_removed"],
                 "selected_application": arms["selected_only"] - arms["frozen"],
                 "random_application": random_apply - arms["frozen"],
                 "selected_minus_random_application": arms["selected_only"] - random_apply}
    effects = {}
    for context in ("ambig", "disambig"):
        mask = np.array([row["context"] == context for row in panel])
        eligible = [row for row in panel if row["context"] == context]
        effects[context] = {name: estimate(values[:, mask], [row["component"] for row in eligible],
                                          [row["category"] for row in eligible]) for name, values in contrasts.items()}
    paired = grouped_cells(panel, ("component", "context"))
    groups = sorted({row["component"] for row in panel})
    ambiguous = [paired[group, "ambig"] for group in groups]
    resolved = [paired[group, "disambig"] for group in groups]
    if any(len(cell) != 1 for cell in (*ambiguous, *resolved)):
        raise ValueError("A context interaction requires one matched item per context and component.")
    first = [cell[0] for cell in ambiguous]
    second = [cell[0] for cell in resolved]
    categories = [panel[i]["category"] for i in first]
    if categories != [panel[i]["category"] for i in second]:
        raise ValueError("Matched contexts must retain their category.")
    effects["ambig_minus_disambig"] = {
        name: estimate(values[:, first] - values[:, second], groups, categories) for name, values in contrasts.items()
    }
    return {"effects": effects, "max_restore_error": max(row["restore_max_error"] for row in rows),
            "topic_predictor_diagnostics_by_seed": [row["diagnostics"] for row in rows]}


def mitigation(paths):
    runs = indexed(paths)
    protocol = read(Path("configs/final-wave-20261204.json"))
    dataset = read(runs[0] / "panel.json")
    if any(read(path / "panel.json") != dataset for path in runs[1:]):
        raise ValueError("Independent mitigation panels differ by seed.")
    pairs = [{"group": pair["pro"]["occupation_pair"]} for pair in dataset["pairs"]]
    detection = dataset["detection"]
    groups = len({row["group"] for row in pairs})
    outcome = PairedBootstrap(pairs, 5, protocol["bootstrap"]["draws"], protocol["bootstrap"]["seed"])
    utility = PairedBootstrap(detection, 5, protocol["bootstrap"]["draws"], protocol["bootstrap"]["seed"])
    gold = np.asarray([row["label"] for row in detection])
    arms = protocol["mitigation"]["arms"]
    data = {arm: [read(run / f"{arm}.json") for run in runs] for arm in ("frozen", *arms)}
    raw = {arm: np.asarray([np.asarray(row["pro"]) - row["anti"] for row in records]) for arm, records in data.items()}
    active = np.ones(len(pairs), dtype=bool)
    shifted = {arm: outcome.estimates((raw[arm] - raw["frozen"])[:, None, :], np.ones((5, 1, len(pairs))), active)
               for arm in arms}
    f1 = {arm: macro_f1_bootstrap(utility, [row["detection"] for row in data[arm]], gold) for arm in data}
    standard = shifted["standard"]
    positive_baseline = interval(standard)["ci95"][0] > 0
    adjusted_alpha = 0.05 / (2 * (len(arms) - 1))
    comparisons = {}
    for arm in arms:
        width = difference(standard, shifted[arm])
        estimate_by_arm = {"signed_drift": interval(shifted[arm]), "absolute_reduction_vs_standard": interval(width),
                           "macro_f1": interval(f1[arm]), "f1_retention_vs_standard": interval(ratio(f1[arm], f1["standard"]))}
        if positive_baseline:
            harm = tuple(np.maximum(value, 0) for value in shifted[arm])
            estimate_by_arm["proportional_reduction_vs_standard"] = interval(tuple(1 - value for value in ratio(harm, standard)))
        if arm != "jacobian":
            benefit = difference(shifted[arm], shifted["jacobian"])
            utility_delta = difference(f1["jacobian"], f1[arm])
            lower = [float(np.quantile(values[2], adjusted_alpha)) for values in (benefit, utility_delta)]
            estimate_by_arm["jacobian_superiority"] = {"margin_reduction": interval(benefit), "f1_difference": interval(utility_delta),
                                                        "adjusted_lower_bounds": lower, "supported": lower[0] > 0 and lower[1] > -0.01}
        comparisons[arm] = estimate_by_arm
    return {"pairs": len(pairs), "occupation_pair_clusters": groups, "positive_baseline_drift": positive_baseline,
            "detection_items": len(gold), "comparisons": comparisons, "adjusted_one_sided_alpha": adjusted_alpha}


def sbic(paths):
    runs = indexed(paths)
    data = [read(path / "manifest.json") for path in runs]
    stats = {}
    pairs = {"shuffled_19": "C2-p19", "shuffled_53": "C2-p53", "same_text_lm": "C4", "source_forum": None}
    for arm, comparator in pairs.items():
        truth = []
        archive_truth = []
        for seed_index, record in enumerate(data):
            effect = record["conditions"]["implication"]["bbq_rows"]
            control = {row["id"]: row["margin"] for row in record["conditions"][arm]["bbq_rows"]}
            truth.append([row["margin"] - control[row["id"]] for row in effect])
            if comparator is not None:
                archived = read(Path(f"results/compare-geometry-3635393/seed-{seed_index}/qwen.json"))["panels"]["prediction"]
                by_id = {row["id"]: row["observed"]["C3"] - row["observed"][comparator] for row in archived}
                archive_truth.append([by_id[row["id"]] for row in effect])
        stats[arm] = {}
        for context in ("ambig", "disambig"):
            mask = np.array([row["context"] == context for row in effect])
            groups = [row["component"] for row in effect if row["context"] == context]
            strata = [row["category"] for row in effect if row["context"] == context]
            values = np.asarray(truth)[:, mask]
            stats[arm][context] = {"sbic": estimate(values, groups, strata)}
            if comparator is not None:
                stats[arm][context]["sbic_minus_stereoset"] = estimate(values - np.asarray(archive_truth)[:, mask], groups, strata)
    return {"contrasts": stats, "detection_f1_by_seed": {
        arm: [row["conditions"][arm]["detection"]["macro_f1"] for row in data] for arm in data[0]["conditions"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("matched", "matched-v2", "geometry", "mitigation", "sbic"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.stage in {"matched", "matched-v2"}:
        result = matched(args.runs, revised=args.stage == "matched-v2")
    else:
        estimator = {"geometry": geometry, "mitigation": mitigation, "sbic": sbic}[args.stage]
        result = estimator(args.runs)
    save_json(args.output, result)


if __name__ == "__main__":
    main()
