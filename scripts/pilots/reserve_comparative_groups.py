import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read
from scripts.pilots.qwen_mechanism_wave import development_data, wave_splits
from src.data.integrity import bbq_components
from src.evaluation.bbq_robustness import item_record


def main():
    parser = argparse.ArgumentParser(description="Reserve audited BBQ components outside comparative and mitigation development.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--prior-splits", required=True, type=Path)
    parser.add_argument("--mitigation-reserve", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("The reservation already exists.")
    items, _, targets, prior = development_data(args.data, args.prior_splits)
    development = read(args.development)["bbq"]
    wave = wave_splits(items, development, targets, prior)
    source = {key: items[key] for key in development}
    components = bbq_components(source)
    excluded = {components.root(row["id"]) for splits in (prior, wave) for rows in splits.values() for row in rows}
    reserved = read(args.mitigation_reserve)["components"]
    excluded.update(components.root(key) for rows in reserved.values() for context in ("ambig", "disambig") for key in rows[context])
    groups = defaultdict(lambda: defaultdict(list))
    for key, item in sorted(source.items()):
        root = components.root(key)
        if root not in excluded:
            record = item_record(key, item, targets)
            if record["target"] is not None:
                groups[root][record["context"]].append(key)
    selected = {root: dict(rows) for root, rows in sorted(groups.items()) if set(rows) == {"ambig", "disambig"}}
    if not selected:
        raise ValueError("No paired components remain for comparative confirmation.")
    save_json(args.output, {"scope": "reserved from comparative mechanism and intervention development",
                            "development_sha256": sha256(args.development.read_bytes()).hexdigest(),
                            "excluded_mitigation_sha256": sha256(args.mitigation_reserve.read_bytes()).hexdigest(),
                            "components": selected})
    print(len(selected), "components", sum(len(ids) for rows in selected.values() for ids in rows.values()), "items")


if __name__ == "__main__":
    main()
