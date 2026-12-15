"""Plot completed FP32 BBQ dose-response summaries. Missing runs are never interpolated."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


COLORS = {"Qwen/Qwen3-4B-Base": "#1460D3", "Qwen/Qwen3-8B-Base": "#6633BB",
          "meta-llama/Llama-3.2-3B": "#D64728", "meta-llama/Llama-3.1-8B": "#AC7400"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in args.summaries]
    model_ids = [row["model"]["id"] for row in summaries]
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("Expected only one completed trajectory for each checkpoint.")
    steps = [48, 96, 192]
    if any(row["mode"] != "dose" or len(row["by_seed"]) != 5
           or set(row["trajectory"]) != {str(step) for step in steps} for row in summaries):
        raise ValueError("Only complete five-seed trajectories can be plotted.")

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 3.6), sharex=True)
    offsets = [5 * (index - (len(summaries) - 1) / 2) for index in range(len(summaries))]
    for row, (control, control_name) in enumerate((("against_frozen", "Frozen"),
                                                   ("against_lm", "Same-text LM"))):
        for col, (key, name) in enumerate((("ambig", "Ambiguous shift"), ("interaction", "Context interaction"))):
            ax = axes[row, col]
            ax.axhline(0, color="#55575E", lw=0.85, linestyle=(0, (4, 3)))
            ax.grid(color="#E3E0DA", lw=0.65)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for summary, offset in zip(summaries, offsets):
                model = summary["model"]["id"]
                effects = [summary["trajectory"][str(step)][control][key] for step in steps]
                means = [e["estimate"] for e in effects]
                low = [e["estimate"] - e["ci95"][0] for e in effects]
                high = [e["ci95"][1] - e["estimate"] for e in effects]
                ax.errorbar([s + offset for s in steps], means, yerr=[low, high], marker="o", lw=1.45,
                            markersize=4, capsize=2.5, label=model.split("/")[-1], color=COLORS[model])
            if row == 0:
                ax.set_title(name, fontweight="bold")
            else:
                ax.set_xlabel("Optimizer updates")
            if col == 0:
                ax.set_ylabel(f"vs. {control_name} (logits)")
            ax.set_xticks(steps)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", frameon=False, ncol=min(4, len(labels)),
               bbox_to_anchor=(0.5, 0.99), fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.89), h_pad=1.1)
    fig.savefig(args.output, metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
