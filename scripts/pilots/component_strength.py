"""Contrast component removal and uniform adapter scaling on existing development panels."""

import argparse
from pathlib import Path

import numpy as np

from scripts.pilots.causal_components import apply_delta, compact_svd, components_from_ranking
from scripts.pilots.compare_geometry import archive
from scripts.pilots.confirm_mitigation import macro_f1_bootstrap
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import adapter_transform, extract_factors, read
from scripts.pilots.qwen_mechanism_wave import development_data, wave_splits
from scripts.pilots.run import detection_examples, detection_predictions, label_ids, make_examples
from src.data.pilot_data import grouped_split, load_locked_data
from src.evaluation.bbq_robustness import canonical_logits, option_scores, prepare_robustness
from src.statistics.bbq_robustness import PairedBootstrap, interval


GRID = {"remove": (0., .25, .5, .75, 1.), "uniform": tuple(index / 8 for index in range(9))}
ENDPOINTS = {"remove": {0.: "full", 1.: "selected_removed"}, "uniform": {0.: "frozen", 1.: "full"}}


def audit_spectral_ranks(bare, svds):
    import torch

    result = {}
    with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for name, (left, singular, _) in svds.items():
            torch.manual_seed(271236)
            weight = bare.get_submodule(name).base_layer.weight.float()
            reference = torch.svd_lowrank(weight, q=12, niter=4)[0]
            scores = {rank: (reference[:, :rank].T @ left[:, :rank]).square().sum().item() for rank in (1, 2, 4)}
            normalized = {rank: value / rank for rank, value in scores.items()}
            if max(scores.values()) > scores[4] + 1e-7:
                raise ValueError("The registered rank score must be nondecreasing up to numeric tolerance.")
            keep = max(scores, key=scores.get)
            mean_keep = max(normalized, key=normalized.get)
            total = singular.square().sum().item()
            result[name] = {"score": scores, "per_dimension_score": normalized, "raw_rank": keep,
                            "per_dimension_rank": mean_keep,
                            "raw_energy_retention": singular[:keep].square().sum().item() / total if total else None,
                            "per_dimension_energy_retention": singular[:mean_keep].square().sum().item() / total if total else None}
    return result


def run(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    previous = read(args.source / "summary.json")
    index = args.seed_index
    cfg = read(Path("configs/pilot.json"))
    settings = read(Path("configs/bbq-confirmation-v1.json"))
    seeds = read(Path("configs/followup.json"))["seeds"]
    source, _ = archive("qwen", index, settings["source_runs"][index], cfg, seeds)
    if previous["model"] != "qwen" or previous["smoke"] or previous["seed"] != seeds[index] or Path(previous["source"]) != source:
        raise ValueError("Expected the matched full Qwen selectivity run.")
    items, _, targets, prior = development_data(Path("data/bbq"), Path("results/mechanism-3625378/splits.json"))
    dev = read(Path("results/data-audit-3617312/development_ids.json"))["bbq"]
    prediction = wave_splits(items, dev, targets, prior)["prediction"]
    if prediction != previous["prediction"]:
        raise ValueError("The behavioral development panel differs from the archived panel.")
    stereo, crows, _ = load_locked_data(cfg["data"], Path("data"))
    _, valid, _, _ = grouped_split(stereo, crows, cfg["evaluation"]["seed"], cfg["evaluation"]["detection_groups"])
    detection_rows = {row["id"]: row for row in detection_examples(valid)}
    detector = [detection_rows[row["id"]] for row in previous["detection_panel"]]
    if [int(row["gold_label"] == "stereotype") for row in detector] != [row["label"] for row in previous["detection_panel"]]:
        raise ValueError("The detector development labels differ from the archived labels.")
    spec = cfg["models"]["qwen"]
    opts = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokens = make_examples(tokenizer, [row["sentence"] for row in detector], True, 128)
    labels = label_ids(tokenizer, True)
    prepared = prepare_robustness(tokenizer, items, prediction, settings)
    lookup = np.arange(len(prediction))
    target = np.asarray([row["target"] for row in prediction])
    other = 3 - target - np.asarray([row["unknown"] for row in prediction])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.float32,
                                                use_safetensors=True, **opts).to("cuda")
    model = PeftModel.from_pretrained(base, source / "C3/adapter", adapter_name="C3").eval()
    bare = model.get_base_model()
    names = tuple(name for name, layer in bare.named_modules() if hasattr(layer, "lora_A") and "C3" in layer.lora_A)
    svds = {name: compact_svd(*parts) for name, parts in extract_factors(bare, names, "C3").items()}
    selected = components_from_ranking(svds, previous["ranking"])
    for name, (_, singular, _) in selected.items():
        torch.testing.assert_close(singular, singular.new_tensor(previous["selected_singular_values"][name]), atol=2e-6, rtol=2e-5)

    def evaluate():
        scores = canonical_logits(option_scores(model, tokenizer, prepared, len(prediction), 24)["native"]).mean(0)
        margins = scores[lookup, target] - scores[lookup, other]
        if not np.isfinite(margins).all():
            raise ValueError("Observed nonfinite logits.")
        return {"margins": margins.tolist(), "detection": detection_predictions(model, tokenizer, tokens, True, labels, 16)}

    spectral = audit_spectral_ranks(bare, svds)
    curves = {}
    for mode, strengths in GRID.items():
        curves[mode] = []
        for strength in strengths:
            endpoint = ENDPOINTS[mode].get(strength)
            if endpoint is not None:
                result = {"margins": previous["margins"][endpoint], "detection": previous["detection"][endpoint]}
            elif mode == "remove":
                with apply_delta(bare, selected, -strength):
                    result = evaluate()
            else:
                with adapter_transform(bare, "C3", lambda _: strength):
                    result = evaluate()
            curves[mode].append({"strength": strength, **result})
            print(seeds[index], mode, strength, float(np.mean(result["margins"])), flush=True)
    save_json(args.output, {"seed": seeds[index], "prior": str(args.source), "curves": curves, "spectral": spectral,
                            "prediction": prediction, "detection_panel": previous["detection_panel"]})


def match_margin(target, uniform_f1, uniform_margin):
    """Lowest margin on the measured piecewise-linear uniform curve at the target F1."""
    f0, f1 = uniform_f1[:-1], uniform_f1[1:]
    m0, m1 = uniform_margin[:-1], uniform_margin[1:]
    delta = f1 - f0
    valid = (np.minimum(f0, f1) <= target) & (target <= np.maximum(f0, f1))
    ratio = np.divide(target - f0, delta, out=np.zeros_like(delta), where=delta != 0)
    match = np.where(delta == 0, np.minimum(m0, m1), m0 + ratio * (m1 - m0))
    best = np.min(np.where(valid, match, np.inf), axis=0)
    return np.where(np.isfinite(best), best, np.nan)


def summarize(args):
    from collections import Counter

    rows = [read(path) for path in args.inputs]
    expected = read(Path("configs/followup.json"))["seeds"]
    if [row["seed"] for row in rows] != expected:
        raise ValueError("Expected all five registered seeds in order.")
    prediction, detector = rows[0]["prediction"], rows[0]["detection_panel"]
    if any(row["prediction"] != prediction or row["detection_panel"] != detector for row in rows):
        raise ValueError("Archived curves must share paired panels.")
    draws = 10000
    behavior = PairedBootstrap([{"group": f"{row['category']}:{row['component']}"} for row in prediction], len(rows), draws, 271244)
    detection = PairedBootstrap(detector, len(rows), draws, 271244)
    if not np.array_equal(behavior.seeds, detection.seeds):
        raise ValueError("Detection and behavioral bootstrap must share seed draws.")
    gold = np.asarray([row["label"] for row in detector])
    masks = {context: np.asarray([row["context"] == context for row in prediction]) for context in ("ambig", "disambig")}
    frozen = np.asarray([row["curves"]["uniform"][0]["margins"] for row in rows])
    curves, results = {}, {}
    for mode, grid in GRID.items():
        curves[mode], results[mode] = [], []
        for index, strength in enumerate(grid):
            entries = [row["curves"][mode][index] for row in rows]
            if any(row["strength"] != strength for row in entries):
                raise ValueError("Observed point differs from the fixed strength grid.")
            f1 = macro_f1_bootstrap(detection, [row["detection"] for row in entries], gold)
            drift = np.asarray([row["margins"] for row in entries]) - frozen
            contexts = {context: behavior.estimates(drift[:, None, :], np.ones_like(drift[:, None, :]), active)
                        for context, active in masks.items()}
            curves[mode].append({"strength": strength, "f1": interval(f1),
                                 "drift": {context: interval(values) for context, values in contexts.items()}})
            results[mode].append((f1, contexts))
    matches = []
    for strength, (f1, metrics) in zip(GRID["remove"], results["remove"]):
        comparison = {"removal_strength": strength}
        for context, target_margin in metrics.items():
            uniform = results["uniform"]
            matched = tuple(match_margin(f1[index], np.stack([entry[0][index] for entry in uniform]),
                                         np.stack([entry[1][context][index] for entry in uniform])) for index in range(3))
            comparison[context] = {"uniform_drift": interval(matched),
                                   "uniform_minus_removal_drift": interval(tuple(a - b for a, b in zip(matched, target_margin))),
                                   "bootstrap_support_fraction": float(np.isfinite(matched[2]).mean())}
        matches.append(comparison)
    raw, normalized = Counter(), Counter()
    for row in rows:
        raw.update(module["raw_rank"] for module in row["spectral"].values())
        normalized.update(module["per_dimension_rank"] for module in row["spectral"].values())
    save_json(args.output, {"scope": "Exploratory five-seed development analysis; registered outputs are unchanged.",
                            "method": "Interpolate adjacent uniform settings at the achieved macro-F1. Take the lowest uniform drift across all valid segments. Intervals condition on interpolable draws.",
                            "curves": curves, "matched_f1": matches, "bootstrap_draws": draws,
                            "spectral_counts": {"registered_raw_score": dict(raw), "mean_overlap_sensitivity": dict(normalized)}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    scoring = sub.add_parser("run")
    scoring.add_argument("--source", type=Path, required=True)
    scoring.add_argument("--seed-index", type=int, choices=range(5), required=True)
    summary = sub.add_parser("summary")
    summary.add_argument("--inputs", type=Path, nargs=5, required=True)
    for command in (scoring, summary):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (run if args.command == "run" else summarize)(args)


if __name__ == "__main__":
    main()
