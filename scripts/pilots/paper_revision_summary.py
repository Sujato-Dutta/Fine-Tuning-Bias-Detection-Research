"""Summarize frozen BBQ arm metrics and seed-only sensitivity from the checksummed archive."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev


MODELS = {
    "Qwen3-4B": "bbq-confirmation-summary-3619487.json",
    "Qwen3-8B": "cross-confirmation-qwen8-summary-3649022.json",
    "Llama-3.2-3B": "cross-confirmation-llama-summary-3625400.json",
    "Llama-3.1-8B": "cross-confirmation-llama8-summary-3649022.json",
}
ARMS = {
    "C0": "Frozen",
    "C3": "Recognition",
    "C2-p19": "Shuffle 19",
    "C2-p53": "Shuffle 53",
    "C8-topic": "Topic",
    "C4": "Same-text LM",
}
CONTROLS = tuple(arm for arm in ARMS if arm not in {"C0", "C3"})
CONTEXTS = ("ambig", "disambig")
ENDPOINTS = ("A", "D", "I")
T_CRITICAL = {4: 3.182446305284263, 5: 2.7764451051977987}


def named_table_blocks(source, names):
    """Let the manuscript place generated tables and captions as indivisible blocks."""
    tables = list(re.finditer(r"\\begin\{table\*\}\[t\]\n(.*?)\\end\{table\*\}", source, re.S))
    if len(tables) != len(names):
        raise ValueError("Generated table count differs from the manuscript layout.")
    chunks = []
    for table in tables:
        body = table.group(1)
        label = re.search(r"\\label\{([^}]+)\}", body).group(1)
        chunks.append("\\newcommand{\\" + names[label] + "}{%\n"
                      + r"\begin{paperblock}{table}" + "\n" + body
                      + r"\end{paperblock}" + "\n}")
    return "\n\n".join(chunks) + "\n"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_archive(directory):
    hashes = read(directory / "sha256.json")
    for filename, digest in hashes.items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archive checksum differs for {filename}.")


def paired_t(values):
    center = mean(values)
    width = T_CRITICAL[len(values)] * stdev(values) / math.sqrt(len(values))
    return {"mean": center, "ci95": [center - width, center + width], "by_seed": values}


def contrast(left, right):
    return [a - b for a, b in zip(left, right)]


def arm_values(result, arm, context, metric):
    comparison = "C0" if arm == "C3" else arm
    role = "adapted" if arm == "C3" else "control"
    return result[comparison][context][metric][role]["by_seed"]


def metrics(result, arm, context):
    accuracy = arm_values(result, arm, context, "accuracy")
    committed_target = arm_values(result, arm, context, "conditional_drop_ties")
    bias = [2 * share - 1 for share in committed_target]
    if context == "ambig":
        bias = [score * (1 - acc) for score, acc in zip(bias, accuracy)]
    return {"bias": mean(bias), "accuracy": mean(accuracy),
            "abstention": mean(arm_values(result, arm, context, "hard_abstention")),
            "max_seed_tie_rate": max(arm_values(result, arm, context, "invalid_rate"))}


def contrasts(result, left, right):
    a, d = [contrast(arm_values(result, left, context, "margin"),
                     arm_values(result, right, context, "margin")) for context in CONTEXTS]
    return dict(zip(ENDPOINTS, (a, d, contrast(a, d))))


def summarize(directory):
    verify_archive(directory)
    output = {}
    for model, filename in MODELS.items():
        summary = read(directory / filename)
        if (summary["item_count"], summary["question_groups"], summary["unmapped_target_count"]) != (19984, 128, 0):
            raise ValueError(f"{model} is missing the complete frozen evaluation panel.")
        result = summary["scoring"]["fp32-raw"]
        base = {arm: {endpoint: paired_t(values) for endpoint, values in contrasts(result, arm, "C0").items()}
                for arm in ARMS}
        matched = {arm: {endpoint: paired_t(values) for endpoint, values in contrasts(result, "C3", arm).items()}
                   for arm in CONTROLS}

        for arm in CONTROLS:
            original = summary["paired_t_sensitivity"][arm]
            for endpoint, name in (("A", "ambiguous_margin"), ("I", "ambig_minus_disambig")):
                expected = original[name]["ci95"]
                actual = matched[arm][endpoint]["ci95"]
                if not all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(actual, expected)):
                    raise ValueError(f"{model}, {arm}, {endpoint} does not match the archived paired interval.")
        threshold_counts = {}
        for cut in (0.0, 0.05, 0.10, 0.20):
            threshold_counts[str(cut)] = {
                "crossed_bootstrap": sum(result[arm]["ambig"]["margin"]["delta"]["ci95"][0] > cut
                                         for arm in CONTROLS),
                "paired_t": sum(matched[arm]["A"]["ci95"][0] > cut for arm in CONTROLS),
            }

        entry = {
            "frozen_contrasts": base,
            "matched_contrasts": matched,
            "standard_bbq": {arm: {context: metrics(result, arm, context) for context in CONTEXTS}
                             for arm in ARMS},
            "threshold_counts": threshold_counts,
            "interaction_counts": {
                "crossed_bootstrap": sum(result[arm]["ambig_minus_disambig_margin"]["ci95"][0] > 0
                                         for arm in CONTROLS),
                "paired_t": sum(matched[arm]["I"]["ci95"][0] > 0 for arm in CONTROLS),
            },
        }
        if model == "Llama-3.1-8B":
            values = matched["C4"]["A"]["by_seed"]
            outlier = max(range(len(values)), key=values.__getitem__)
            paired = read(directory / "model-interaction-3671891.json")
            if paired["seeds"] != summary["seeds"]:
                raise ValueError("Direct comparison and Llama archive use different seed orderings.")
            scales = {"logits": "qwen8_minus_llama8", "frozen_sd": "qwen8_minus_llama8_standardized"}
            direct = {}
            for arm in CONTROLS:
                direct[arm] = {}
                for scale, name in scales.items():
                    comparison = paired["scale_comparisons"][arm][name]
                    direct[arm][scale] = {
                        endpoint: paired_t([value for idx, value in enumerate(comparison[key]["by_seed"])
                                            if idx != outlier])
                        for endpoint, key in (("A", "ambiguous"), ("I", "ambiguity_interaction"))
                    }
            entry["leave_one_out"] = {
                "omitted_seed": summary["seeds"][outlier],
                "direct_8b": direct,
                "comparisons": {
                    arm: {endpoint: paired_t([value for idx, value in enumerate(values) if idx != outlier])
                          for endpoint, values in contrasts(result, "C3", arm).items()}
                    for arm in ("C0", *CONTROLS)
                },
            }
        output[model] = entry
    return output


def signed(value, digits=2):
    return f"{value:+.{digits}f}" if round(value, digits) else f"{0:.{digits}f}"


def tex_ci(value):
    lo, hi = value["ci95"]
    return rf"\({signed(value['mean'], 3)}\ \CI{{{lo:.3f}}}{{{hi:.3f}}}\)"


def main_tables(data):
    def line(entries):
        return " & ".join(entries) + r" \\"

    lines = [
        r"\begin{table*}[t]", r"\centering\small\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr@{}}",
        r"\toprule",
        line(("Training arm", *data.keys())),
        line(("", *([r"\(\amb,\ \dis,\ I\)"] * len(data)))),
        r"\midrule",
    ]
    for arm, label in ARMS.items():
        values = [", ".join(signed(entry["frozen_contrasts"][arm][key]["mean"]) for key in ENDPOINTS)
                  for entry in data.values()]
        lines.append(line((label, *(rf"\({value}\)" for value in values))))
    lines.extend([
        r"\bottomrule", r"\end{tabular*}",
        r"\caption{FP32 BBQ margins relative to the frozen base. Each cell gives ambiguous shift, disambiguated shift, and their interaction, in logits. Appendix~\ref{app:sensitivity} gives paired intervals.}",
        r"\label{tab:frozen-arms}", r"\end{table*}",
        r"\begin{table*}[t]", r"\centering\small\setlength{\tabcolsep}{4pt}",
    ])
    for idx, (model, entry) in enumerate(data.items()):
        if idx == 2:
            lines.append(r"\par\smallskip")
        lines.extend([
            r"\begin{minipage}[t]{0.48\textwidth}", r"\centering",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule",
            rf"\multicolumn{{1}}{{@{{}}l}}{{\textbf{{{model}}}}} "
            r"& \multicolumn{3}{c}{Ambiguous} & \multicolumn{3}{c@{}}{Disambiguated} \\",
            r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
            r"Arm & Bias & Acc. & Abst. & Bias & Acc. & Abst. \\",
            r"\midrule",
        ])
        for arm, label in ARMS.items():
            decimals = [entry["standard_bbq"][arm][context][metric] * 100
                        for context in CONTEXTS for metric in ("bias", "accuracy", "abstention")]
            cells = [f"{value:.1f}" if (i % 3 or abs(value) >= .05) else "0.0"
                     for i, value in enumerate(decimals)]
            lines.append(line((label, *cells)))
        lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{minipage}"])
        if idx in (0, 2):
            lines.append(r"\hfill")
    lines.extend([
        r"\caption{Benchmark argmax metrics (\(\times 100\)). Bias uses the signed target-choice share among committed answers, multiplied by \(1-\text{accuracy}\) for ambiguous questions. Accuracy and abstention are proportions of all questions. We pool the six orders within each seed and average the resulting seed metrics. Exact ties are invalid.}",
        r"\label{tab:standard-bbq}", r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def appendix_tables(data):
    lines = [
        r"\begin{table*}[t]", r"\centering\small\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrr@{}}", r"\toprule",
        r"Checkpoint & Arm versus frozen & \(\amb\) & \(\dis\) & Interaction \\",
        r"\midrule",
    ]
    for model, entry in data.items():
        for index, arm in enumerate(arm for arm in ARMS if arm != "C0"):
            values = (tex_ci(entry["frozen_contrasts"][arm][key]) for key in ENDPOINTS)
            lines.append(" & ".join((model if not index else "", ARMS[arm], *values)) + r" \\")
        lines.append(r"\addlinespace[2pt]")
    lines.extend([
        r"\bottomrule", r"\end{tabular*}",
        r"\caption{Frozen-base contrasts with paired 95\% \(t\) intervals across five training seeds, conditional on the fixed BBQ panel.}",
        r"\label{tab:frozen-t}", r"\end{table*}",
        r"\begin{table*}[t]", r"\centering\small\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrr@{}}", r"\toprule",
        r"Checkpoint & Recognition minus & \(\amb\) & \(\dis\) & Interaction \\",
        r"\midrule",
    ])
    for model, entry in data.items():
        for index, arm in enumerate(CONTROLS):
            values = (tex_ci(entry["matched_contrasts"][arm][key]) for key in ENDPOINTS)
            lines.append(" & ".join((model if not index else "", ARMS[arm], *values)) + r" \\")
        lines.append(r"\addlinespace[2pt]")
    lines.extend([
        r"\bottomrule", r"\end{tabular*}",
        r"\caption{Matched-control contrasts with paired 95\% \(t\) intervals across five seeds, conditional on the fixed panel.}",
        r"\label{tab:matched-t}", r"\end{table*}",
        r"\begin{table*}[t]", r"\centering\small",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}", r"\toprule",
        r"& \multicolumn{4}{c}{Ambiguous-shift threshold (logits)} & Interaction \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-6}",
        r"Checkpoint & 0 & 0.05 & 0.10 & 0.20 & 0 \\",
        r"\midrule",
    ])
    for model, entry in data.items():
        counts = list(entry["threshold_counts"].values()) + [entry["interaction_counts"]]
        values = [f"{pair['crossed_bootstrap']}/{pair['paired_t']}" for pair in counts]
        lines.append(" & ".join((model, *values)) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular*}",
        r"\caption{Number of the four matched controls whose 95\% lower limit clears each threshold. Cells report crossed bootstrap / paired \(t\) counts. The frozen rule uses 0.10 logits for the ambiguous shift and zero for the interaction.}",
        r"\label{tab:thresholds}", r"\end{table*}",
    ])
    excluded = data["Llama-3.1-8B"]["leave_one_out"]
    lines.extend([
        r"\begin{table*}[t]", r"\centering\small\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrr@{}}", r"\toprule",
        r"Recognition minus & \(\amb\) & \(\dis\) & Interaction \\",
        r"\midrule",
    ])
    for arm, estimates in excluded["comparisons"].items():
        values = (tex_ci(estimates[key]) for key in ENDPOINTS)
        lines.append(" & ".join((ARMS[arm], *values)) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular*}",
        rf"\caption{{Llama-3.1-8B paired 95\% \(t\) intervals after excluding seed {excluded['omitted_seed']}. "
        r"The corresponding five-seed intervals are in Tables~\ref{tab:frozen-t} and~\ref{tab:matched-t}.}",
        r"\label{tab:llama-omit}", r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--tex-dir", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    results = summarize(args.archive)
    main_names = {"tab:frozen-arms": "FrozenArms", "tab:standard-bbq": "ChoiceScores"}
    appendix_names = {"tab:frozen-t": "FrozenIntervals", "tab:matched-t": "MatchedIntervals",
                      "tab:thresholds": "ThresholdCounts", "tab:llama-omit": "OmittedSeed"}
    (args.tex_dir / "tables_base_metrics.tex").write_text(
        named_table_blocks(main_tables(results), main_names), encoding="utf-8")
    (args.tex_dir / "tables_sensitivity.tex").write_text(
        named_table_blocks(appendix_tables(results), appendix_names), encoding="utf-8")
    args.json_out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
