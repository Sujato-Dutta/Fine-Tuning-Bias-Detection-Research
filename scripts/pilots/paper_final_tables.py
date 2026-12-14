"""Render the production claim tables after all registered evidence is available."""

import argparse
from hashlib import sha256
from pathlib import Path

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read


CONTROLS = ("C2-p19", "C2-p53", "C8-topic", "C4")


def display(row, scale=1):
    point, bounds = row["estimate"], row["ci95"]
    if point is None or bounds is None:
        return "Unavailable"
    return f"{scale * point:+.3f} [{scale * bounds[0]:+.3f}, {scale * bounds[1]:+.3f}]"


def table(lines, headers, rows):
    lines.extend(("", "| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"))
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def bbq_tables(lines, reports):
    rows = []
    for model, report in reports.items():
        if report["item_count"] != 19984 or len(report["seeds"]) != 5:
            raise ValueError(f"Unexpected frozen scoring population for {model}.")
        if report["settings"]["minimum_confirmed_margin"] != 0.10:
            raise ValueError(f"Frozen margin threshold changed for {model}.")
        score = report["scoring"]["fp32-raw"]
        for control in CONTROLS:
            rows.append((model, control, display(score[control]["ambig"]["margin"]["delta"]),
                         display(score[control]["ambig_minus_disambig_margin"])))
    lines.extend(("## Contextual effect and cross-model replication", "",
                  "The four matching controls use the frozen threshold and all 19,984 items per model. "
                  "The table reports logit differences with paired 95% intervals."))
    table(lines, ("Checkpoint", "Comparator", "Ambiguous drift", "Ambiguity interaction"), rows)
    table(lines, ("Checkpoint", "Frozen contextual decision", "Frozen amplification decision"), (
        (name, "Passed" if item["confirm_contextual_effect"] else "Failed",
         "Passed" if item["confirm_ambiguity_amplification"] else "Failed") for name, item in reports.items()
    ))
    lines.append("The paired scale and family interaction artifact is the direct test of model differences. "
                 "Each family and size cell represents a single checkpoint.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selectivity-array", type=int, required=True)
    parser.add_argument("--overhead-job", type=int, required=True)
    parser.add_argument("--mitigation-array", type=int, default=3642776)
    parser.add_argument("--sbic-array", type=int, default=3642777)
    parser.add_argument("--generation-audit-job", type=int)
    parser.add_argument("--scale-run", type=int, default=3632057)
    parser.add_argument("--scale-interaction-job", type=int, default=3635474)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path("results")
    paths = {
        "audit": root / "paper-data-audit-20261205.json",
        "qwen4": root / "bbq-confirmation-summary-3619487.json",
        "llama3": root / "cross-confirmation-llama-summary-3625400.json",
        "qwen8": root / f"cross-confirmation-qwen8-summary-{args.scale_run}.json",
        "llama8": root / f"cross-confirmation-llama8-summary-{args.scale_run}.json",
        "8b_interactions": root / f"model-interaction-{args.scale_interaction_job}.json",
        "matched": root / "final-matched-v2-summary-3642958.json",
        "sbic": root / f"final-sbic-summary-{args.sbic_array}.json",
        "mitigation": root / f"final-mitigation-summary-{args.mitigation_array}.json",
        "overhead": root / f"mitigation-overhead-{args.overhead_job}.json",
        "selectivity": root / f"causal-selectivity-summary-{args.selectivity_array}.json",
        "bbq_protocol": Path("configs/bbq-confirmation-v1.json"),
        "matched_protocol": Path("configs/final-wave-matched-v2-20261204.json"),
        "selectivity_protocol": Path("configs/causal-selectivity-20261205.json"),
    }
    if args.generation_audit_job:
        paths["generation_format"] = root / f"generation-format-audit-{args.generation_audit_job}.json"
    reports = {name: read(path) for name, path in paths.items()}
    lines = ["# Final experimental results", "",
             "The experiment registry documents the original sentence-level negative result, the mitigation reserve study, "
             "the methods audit, and the closest related work. The following tables add the registered production outputs."]
    bbq_tables(lines, {key: reports[key] for key in ("qwen4", "llama3", "qwen8", "llama8")})
    table(lines, ("Direct comparison", "Training control", "Ambiguous difference", "Ambiguity interaction difference"), (
        (comparison, control, display(result["ambiguous"]), display(result["ambiguity_interaction"]))
        for control, entry in reports["8b_interactions"]["scale_comparisons"].items()
        for comparison, result in entry.items()
    ))

    lines.extend(("", "## Matched contexts and natural generation", "",
                  "The taught-domain comparison is social minus non-social in ambiguous scenarios. "
                  "Generation differences use unconditional prior choices and retain invalid answers in the denominator."))
    matched = reports["matched"]
    table(lines, ("Checkpoint", "Comparator", "Taught-domain logit effect", "Taught-domain generation change, pp"), (
        (model, control, display(r["comparisons"][control]["taught_social_minus_taught_nonsocial"]["ambiguous"]),
         display(r["generated_answer_contrasts"][control]["taught_social_minus_taught_nonsocial"]["ambiguous"], 100)
         if control in r["generated_answer_contrasts"] else "Generation arm absent")
        for model, r in matched.items() for control in CONTROLS
    ))
    table(lines, ("Checkpoint", "Comparator", "WinoBias generated pro-minus-anti accuracy change, pp"), (
        (model, control, display(r["annotated_pro_minus_anti_accuracy"], 100))
        for model, row in matched.items() for control, r in row["generated_answer_contrasts"].items()
        if "annotated_pro_minus_anti_accuracy" in r
    ))
    sbic = reports["sbic"]
    lines.extend(("## Social Bias Frames transfer", "",
                  "The dataset interaction uses the same matched shuffled or LM comparator in both studies."))
    table(lines, ("Comparator", "SBIC ambiguous shift", "SBIC minus StereoSet"), (
        (control, display(row["ambig"]["sbic"]),
         display(row["ambig"]["sbic_minus_stereoset"]) if "sbic_minus_stereoset" in row["ambig"] else "No common control")
        for control, row in sbic["contrasts"].items()
    ))
    lines.extend(("## Causal selectivity and generalization", "",
                  "The joint screen requires a positive adjusted lower confidence bound on drift reduction versus "
                  "random removal and a lower F1 change above −0.01 versus the intact adapter."))
    selectivity = reports["selectivity"]["models"]
    table(lines, ("Checkpoint", "Joint removal selectivity", "Adjusted drift lower bound", "Adjusted F1 lower bound"), (
        (model, "Supported" if row["selectivity"]["supported"] else "Unsupported",
         f'{row["selectivity"]["ambiguous_drift_reduction_vs_random_lower"]:+.3f}',
         f'{row["selectivity"]["f1_difference_vs_intact_lower"]:+.4f}')
        for model, row in selectivity.items()
    ))
    table(lines, ("Checkpoint", "Intact vs frozen ambiguous drift", "Selected removal vs frozen ambiguous drift"), (
        (model, display(row["intact_minus_frozen"]["ambiguous"]),
         display(row["selected_removed_minus_frozen"]["ambiguous"])) for model, row in selectivity.items()
    ))
    table(lines, ("Checkpoint", "Intervention", "Control", "Ambiguous logit effect", "Context interaction", "F1 change, pp"), (
        (model, kind, control, display(v["behavior"]["ambiguous"]), display(v["behavior"]["ambiguous_minus_disambiguated"]),
         display(v["detection_f1_difference"], 100))
        for model, row in selectivity.items() for kind, arms in row["interventions"].items() for control, v in arms.items()
    ))
    table(lines, ("Checkpoint", "Detection condition", "Macro-F1, %"), (
        (model, arm, display(metric, 100)) for model, row in selectivity.items() for arm, metric in row["detection_f1"].items()
    ))
    table(lines, ("Qwen-minus-Llama intervention", "Ambiguous difference", "Context interaction difference"), (
        (arm, display(row["ambiguous"]), display(row["ambiguous_minus_disambiguated"]))
        for arm, row in reports["selectivity"]["paired_qwen_minus_llama_raw_logits"].items()
    ))
    lines.extend(("## Mitigation superiority and compute", "",
                  "The joint decision uses paired multiplicity-adjusted lower bounds for drift reduction and F1 "
                  "noninferiority. The cost ratios use synchronized training-step timing on one A100."))
    mitigation = reports["mitigation"]
    table(lines, ("Baseline", "Jacobian margin reduction", "Jacobian F1 difference, pp", "Adjusted superiority"), (
        (name, display(arm["margin_reduction"]), display(arm["f1_difference"], 100),
         "Supported" if arm["supported"] else "Unsupported")
        for name, row in mitigation["comparisons"].items() if (arm := row.get("jacobian_superiority"))
    ))
    table(lines, ("Arm", "Training time vs standard", "Peak allocated GiB"), (
        (name, f"{ratio:.2f}×", f'{max(t["peak_allocated_cuda_bytes"] for t in reports["overhead"]["arms"][name]) / 2**30:.2f}')
        for name, ratio in reports["overhead"]["mean_step_slowdown_vs_standard"].items()
    ))
    lines.append("The spectral post-filter is timed separately in the overhead artifact. These run times are from "
                 "short repeated matched-data measurements.")
    lines.append("The registered SLoRA-Post arm uses raw squared overlap between nested singular subspaces. "
                 "The score is nondecreasing in rank, making rank 4 a maximizer by construction. "
                 "Interpret its result as a comparison with rank-4 spectral truncation.")
    lines.extend(("", "## Evidence artifacts", ""))
    lines.extend(f"- [{name}]({path.name})" for name, path in paths.items())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    hashes = {}
    for path in paths.values():
        content = path.read_bytes()
        hashes[path.name] = sha256(content).hexdigest()
        (args.output / path.name).write_bytes(content)
    save_json(args.output / "sha256.json", hashes)


if __name__ == "__main__":
    main()
