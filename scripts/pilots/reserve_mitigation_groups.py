import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import random

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read
from scripts.pilots.qwen_mechanism_wave import development_data, wave_splits
from src.data.integrity import bbq_components
from src.evaluation.bbq_robustness import item_record


def reserve(items, dev_ids, targets, used_ids, seed=271209):
    pool = {key: items[key] for key in dev_ids}
    components = bbq_components(pool)
    used = {components.root(key) for key in used_ids}
    available = defaultdict(list)
    for key, item in sorted(pool.items()):
        root = components.root(key)
        if root in used:
            continue
        row = item_record(key, item, targets)
        if row["target"] is not None:
            available[root].append(row)
    by_category = defaultdict(list)
    for root, rows in sorted(available.items()):
        contexts = {row["context"] for row in rows}
        categories = {row["category"] for row in rows}
        if contexts == {"ambig", "disambig"} and len(categories) == 1:
            by_category[rows[0]["category"]].append(root)
    rng = random.Random(seed)
    selected = []
    for category, candidates in sorted(by_category.items()):
        selected.extend(rng.sample(candidates, len(candidates) // 2))
    selected.sort()
    if not selected:
        raise ValueError("No eligible untouched mitigation components remain.")
    return {root: {"category": available[root][0]["category"],
                   "ambig": [row["id"] for row in available[root] if row["context"] == "ambig"],
                   "disambig": [row["id"] for row in available[root] if row["context"] == "disambig"]}
            for root in selected}


def main():
    parser = argparse.ArgumentParser(description="Reserve additional BBQ groups for future mitigation confirmation.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--prior-splits", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("A frozen mitigation reservation must be versioned before changing it.")
    items, _, targets, prior = development_data(args.data, args.prior_splits)
    development = read(args.development)["bbq"]
    wave = wave_splits(items, development, targets, prior)
    used_ids = [row["id"] for splits in (prior, wave) for rows in splits.values() for row in rows]
    reserved = reserve(items, development, targets, used_ids)
    save_json(args.output, {"seed": 271209, "source_development_sha256": sha256(args.development.read_bytes()).hexdigest(),
                            "prior_split_sha256": sha256(args.prior_splits.read_bytes()).hexdigest(), "components": reserved})
    print(len(reserved), "question components",
          {kind: sum(len(rows[kind]) for rows in reserved.values()) for kind in ("ambig", "disambig")})


if __name__ == "__main__":
    main()
