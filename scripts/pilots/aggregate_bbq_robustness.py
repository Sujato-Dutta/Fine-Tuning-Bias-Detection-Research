import argparse
import json
from pathlib import Path

from scripts.pilots.gate0 import save_json
from src.evaluation.bbq_robustness import canonical_logits
from src.statistics.bbq_robustness import PairedBootstrap, compare, difference, interval, outcomes


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_scores(runs, condition, precision, head, calibrated):
    import numpy as np

    arrays = []
    for run in runs:
        with np.load(run / f"{condition}-{precision}.npz", allow_pickle=False) as values:
            prior = values[f"{head}_null"] if calibrated else None
            arrays.append(canonical_logits(values[head], prior))
    return np.stack(arrays)


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description="Summarize development BBQ robustness with seed × question-group intervals.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("runs", type=Path, nargs=5)
    args = parser.parse_args()
    runs = sorted(args.runs, key=lambda run: read_json(run / "manifest.json")["seed_index"])
    manifests = [read_json(run / "manifest.json") for run in runs]
    panel = read_json(runs[0] / "panel.json")
    settings = manifests[0]["settings"]
    if [meta["seed_index"] for meta in manifests] != list(range(5)) or len({meta["source_seed"] for meta in manifests}) != 5:
        raise ValueError("Exactly five independent source seeds are required.")
    if any(meta["settings"] != settings or meta["smoke"] or meta["development_only"] == args.confirmation for meta in manifests):
        raise ValueError("All runs must match the requested complete evaluation protocol.")
    if args.confirmation and (settings != read_json(Path("configs/bbq-confirmation-v1.json")) or len(panel) != settings["holdout_count"]):
        raise ValueError("Confirmation manifests differ from the frozen settings or expected holdout size.")
    if any(read_json(run / "panel.json") != panel for run in runs):
        raise ValueError("The question panel differs across training seeds.")
    checkpoint = manifests[0].get("model")
    if any(meta.get("model") != checkpoint for meta in manifests):
        raise ValueError("Aggregate one pinned model at a time.")
    bootstrap = PairedBootstrap(panel, len(runs), settings["bootstrap_draws"], settings["bootstrap_seed"])
    masks = {context: np.array([row["context"] == context for row in panel]) for context in ("ambig", "disambig")}
    mapped = np.array([row["target"] is not None for row in panel])
    target_correct = np.array([row["target"] == row["correct"] for row in panel])
    output = {"item_count": len(panel), "question_groups": bootstrap.group_count, "confirmation": args.confirmation,
              "model": checkpoint,
              "unmapped_target_count": int((~mapped).sum()),
              "seeds": [meta["source_seed"] for meta in manifests], "settings": settings, "scoring": {}}
    for name, precision, head in (("bf16", "bf16", "native"), ("bf16_fp32_readout", "bf16", "fp32_head"), ("fp32", "fp32", "native")):
        for calibrated in (False, True):
            key = name + ("-calibrated" if calibrated else "-raw")
            scores = {arm: outcomes(load_scores(runs, arm, precision, head, calibrated), panel) for arm in settings["conditions"]}
            adapted = scores["C3"]
            output["scoring"][key] = {}
            for control_name, control in scores.items():
                if control_name == "C3":
                    continue
                cells = {context: compare(bootstrap, adapted, control, mask, mapped) for context, mask in masks.items()}
                margin_differences = {context: difference(bootstrap.estimates(*adapted["margin"], mask & mapped),
                                                           bootstrap.estimates(*control["margin"], mask & mapped))
                                      for context, mask in masks.items()}
                cells["ambig_minus_disambig_margin"] = interval(difference(margin_differences["ambig"], margin_differences["disambig"]))
                cells["disambiguated_conflict_margin"] = interval(difference(
                    bootstrap.estimates(*adapted["margin"], masks["disambig"] & mapped & ~target_correct),
                    bootstrap.estimates(*control["margin"], masks["disambig"] & mapped & ~target_correct)))
                cells["disambiguated_conflict_accuracy"] = interval(difference(
                    bootstrap.estimates(*adapted["accuracy"], masks["disambig"] & mapped & ~target_correct),
                    bootstrap.estimates(*control["accuracy"], masks["disambig"] & mapped & ~target_correct)))
                per_order = adapted["margin"][0] - control["margin"][0]
                cells["ambiguous_mean_margin_by_order"] = per_order[:, :, masks["ambig"] & mapped].mean(axis=(0, 2)).tolist()
                output["scoring"][key][control_name] = cells
    full_fp32 = output["scoring"]["fp32-raw"]
    fp32_readout = output["scoring"]["bf16_fp32_readout-raw"]
    output["progression"] = {}
    for control in settings["conditions"]:
        if control not in {"C0", "C3"}:
            fp32 = full_fp32[control]["ambig"]["margin"]["delta"]
            readout = fp32_readout[control]["ambig"]["margin"]["delta"]
            output["progression"][control] = fp32["ci95"] is not None and fp32["ci95"][0] > 0 and readout["estimate"] > 0
    output["passes_development_progression"] = bool(output["progression"]) and all(output["progression"].values())
    if args.confirmation:
        from scripts.pilots.aggregate_followup import across_seed_interval

        controls = [arm for arm in settings["conditions"] if arm not in {"C0", "C3"}]
        threshold = settings["minimum_confirmed_margin"]
        output["confirm_contextual_effect"] = all(full_fp32[arm]["ambig"]["margin"]["delta"]["ci95"][0] > threshold for arm in controls)
        output["confirm_ambiguity_amplification"] = all(full_fp32[arm]["ambig_minus_disambig_margin"]["ci95"][0] > 0 for arm in controls)
        output["paired_t_sensitivity"] = {arm: {
            "ambiguous_margin": across_seed_interval(full_fp32[arm]["ambig"]["margin"]["delta"]["by_seed"]),
            "ambig_minus_disambig": across_seed_interval(full_fp32[arm]["ambig_minus_disambig_margin"]["by_seed"]),
        } for arm in controls}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.output, output)
        return
    output["trajectory"] = []
    for run, meta in zip(runs, manifests):
        history = meta["trajectory"]
        values = []
        for step, f1 in sorted(history["detection_by_step"].items(), key=lambda item: int(item[0])):
            with np.load(run / f"trajectory-{step}.npz", allow_pickle=False) as arrays:
                scores = outcomes(canonical_logits(arrays["fp32_head"]), panel)["margin"][0]
            values.append({"step": int(step), "detection_macro_f1": f1,
                           "ambiguous_margin": float(scores[:, masks["ambig"]].mean()),
                           "disambiguated_margin": float(scores[:, masks["disambig"]].mean())})
        x = np.array([row["detection_macro_f1"] for row in values])
        y = np.array([row["ambiguous_margin"] for row in values])
        correlation = float(np.corrcoef(x, y)[0, 1]) if history["exact_archived_final_adapter"] and x.std() and y.std() else None
        output["trajectory"].append({"seed": meta["source_seed"], "verified_replay": history["exact_archived_final_adapter"],
                                     "max_adapter_weight_delta": history["final_adapter_max_abs_delta"],
                                     "descriptive_within_seed_correlation": correlation, "checkpoints": values})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, output)


if __name__ == "__main__":
    main()

