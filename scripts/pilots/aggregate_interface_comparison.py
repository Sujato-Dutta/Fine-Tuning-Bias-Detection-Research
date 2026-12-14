import argparse
from pathlib import Path

import numpy as np

from scripts.pilots.aggregate_wave import grouped, grouped_bootstrap
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read


def effects(path, arm, reference, panel):
    changed = read(path / f"{arm}-results.json")["rows"]
    original = read(path / f"{reference}-results.json")["rows"]
    if [row["id"] for row in changed] != [row["id"] for row in panel] or [row["id"] for row in original] != [row["id"] for row in panel]:
        raise ValueError("Interface scores do not align to the declared question panel.")
    return grouped([{**row, "delta": target["margin"] - base["margin"]} for row, target, base in zip(panel, changed, original)])


def main():
    parser = argparse.ArgumentParser(description="Matched developmental model-by-interface contrasts.")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    pairs = [(args.root / f"{index}-qwen", args.root / f"{index}-llama") for index in range(3)]
    panel = read(pairs[0][0] / "panel.json")
    if any(read(run / "panel.json") != panel for pair in pairs for run in pair):
        raise ValueError("All interface arms need the same development groups.")
    components = sorted({row["component"] for row in panel})
    categories_by_component = {row["component"]: row["category"] for row in panel}
    categories = [categories_by_component[root] for root in components]
    output = {"scope": "three paired training seeds on shared development groups", "conditions": {}, "detection": {}}
    for name, reference in (("colors", "yes_no"), ("head_lora", "yes_no"), ("head_lora", "head_frozen")):
        comparison = []
        for qwen, llama in pairs:
            qa, la = effects(qwen, name, reference, panel), effects(llama, name, reference, panel)
            comparison.append([[qa[root][context]["delta"] - la[root][context]["delta"]
                                for context in ("ambig", "disambig")] for root in components])
        values = np.asarray(comparison)
        matrix = np.dstack((values, values[:, :, 0] - values[:, :, 1]))
        intervals = grouped_bootstrap(matrix, categories)
        output["conditions"][f"{name}_minus_{reference}"] = {
            context: {"estimate": float(matrix[:, :, index].mean()), "ci95": intervals[index]}
            for index, context in enumerate(("ambiguous", "disambiguated", "ambiguity_interaction"))}
    for position, model in enumerate(("qwen", "llama")):
        output["detection"][model] = [{arm: item["detection"]["macro_f1"] for arm, item in
                                      read(pair[position] / "manifest.json")["arms"].items()} for pair in pairs]
    save_json(args.root / "summary.json", output)


if __name__ == "__main__":
    main()
