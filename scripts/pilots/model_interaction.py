import argparse
import json
from pathlib import Path

import numpy as np

from scripts.pilots.aggregate_bbq_robustness import load_scores
from scripts.pilots.gate0 import save_json
from src.statistics.bbq_robustness import PairedBootstrap, difference, interval, outcomes


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_interaction(first, second, bootstrap, masks):
    """Contrast paired within-model supervision effects on a common panel."""
    if first.shape != second.shape:
        raise ValueError("Both model contrasts need the same seed, order, and item axes.")
    effect = first.astype(np.float64) - second.astype(np.float64)
    denominator = np.ones_like(effect)
    ambiguous = bootstrap.estimates(effect, denominator, masks["ambig"])
    disambiguated = bootstrap.estimates(effect, denominator, masks["disambig"])
    return {"ambiguous": interval(ambiguous), "disambiguated": interval(disambiguated),
            "ambiguity_interaction": interval(difference(ambiguous, disambiguated))}


def audit(runs, spec, seeds, settings, panel=None):
    manifests = [(path, read(path / "manifest.json")) for path in runs]
    manifests.sort(key=lambda pair: pair[1]["seed_index"])
    if [row["seed_index"] for _, row in manifests] != list(range(5)):
        raise ValueError("Expected one archive for each frozen seed index.")
    if [row["source_seed"] for _, row in manifests] != seeds:
        raise ValueError("Source seeds differ between model conditions.")
    for path, row in manifests:
        if row["model"] != spec or row["smoke"] or row["development_only"] or row["settings"] != settings:
            raise ValueError("Expected the pinned complete frozen-protocol run.")
        items = read(path / "panel.json")
        if panel is None:
            panel = items
        elif items != panel:
            raise ValueError("The two models must use the identical held-out question panel.")
    return [path for path, _ in manifests], panel


def main():
    parser = argparse.ArgumentParser(description="Retrospective paired model-by-supervision contrast on completed frozen scores.")
    parser.add_argument("--qwen", type=Path, nargs=5, required=True)
    parser.add_argument("--llama", type=Path, nargs=5, required=True)
    parser.add_argument("--qwen8", type=Path, nargs=5)
    parser.add_argument("--llama8", type=Path, nargs=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.qwen8 is None) != (args.llama8 is None):
        parser.error("The scale comparison requires both matched 8B score sets.")
    models = read(Path("configs/pilot.json"))["models"]
    settings = read(Path("configs/bbq-confirmation-v1.json"))
    seeds = read(Path("configs/followup.json"))["seeds"]
    qwen, panel = audit(args.qwen, models["qwen"], seeds, settings)
    llama, _ = audit(args.llama, models["llama"], seeds, settings, panel)
    run_families = {"qwen": qwen, "llama": llama}
    if args.qwen8:
        scaled = read(Path("configs/followup.json"))["models"]
        run_families["qwen8"], _ = audit(args.qwen8, scaled["qwen8"], seeds, settings, panel)
        run_families["llama8"], _ = audit(args.llama8, scaled["llama8"], seeds, settings, panel)
    if len(panel) != settings["holdout_count"]:
        raise ValueError("Unexpected frozen panel size.")
    bootstrap = PairedBootstrap(panel, len(seeds), settings["bootstrap_draws"], settings["bootstrap_seed"])
    masks = {context: np.array([row["target"] is not None and row["context"] == context for row in panel])
             for context in ("ambig", "disambig")}

    def margin(runs, condition):
        return outcomes(load_scores(runs, condition, "fp32", "native", False), panel)["margin"][0]

    adapted = {model: margin(runs, "C3") for model, runs in run_families.items()}
    mapped = masks["ambig"] | masks["disambig"]
    base_sd = {model: float(np.std(margin(runs, "C0").mean(axis=(0, 1))[mapped], ddof=1))
               for model, runs in run_families.items()}
    if any(not np.isfinite(value) or value <= 0 for value in base_sd.values()):
        raise ValueError("A model has no usable frozen logit-margin scale.")
    contrasts = {}
    standardized = {}
    scale_contrasts = {}
    for control in settings["conditions"]:
        if control not in ("C0", "C3"):
            effects = {model: adapted[model] - margin(runs, control) for model, runs in run_families.items()}
            contrasts[control] = paired_interaction(effects["qwen"], effects["llama"], bootstrap, masks)
            standardized[control] = paired_interaction(effects["qwen"] / base_sd["qwen"], effects["llama"] / base_sd["llama"],
                                                        bootstrap, masks)
            if args.qwen8:
                families_8b = effects["qwen8"] - effects["llama8"]
                families_small = effects["qwen"] - effects["llama"]
                scale_contrasts[control] = {
                    "qwen8_minus_llama8": paired_interaction(effects["qwen8"], effects["llama8"], bootstrap, masks),
                    "qwen8_minus_llama8_standardized": paired_interaction(effects["qwen8"] / base_sd["qwen8"],
                                                                          effects["llama8"] / base_sd["llama8"], bootstrap, masks),
                    "family_gap_change": paired_interaction(families_8b, families_small, bootstrap, masks),
                    "qwen8_minus_qwen4": paired_interaction(effects["qwen8"], effects["qwen"], bootstrap, masks),
                    "llama8_minus_llama3": paired_interaction(effects["llama8"], effects["llama"], bootstrap, masks),
                }
    save_json(args.output, {"scope": "retrospective contrast of completed frozen scores", "direction": "Qwen minus Llama",
                            "file_sources": {model: [str(path) for path in runs] for model, runs in run_families.items()},
                            "item_count": len(panel), "seeds": seeds, "comparisons": contrasts, "frozen_margin_sd": base_sd,
                            "standardized_comparisons": standardized, "scale_comparisons": scale_contrasts,
                            "scale_scope": "The Llama contrast changes checkpoint generation and parameter count."})


if __name__ == "__main__":
    main()
