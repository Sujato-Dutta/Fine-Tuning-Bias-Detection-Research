import argparse
from collections import Counter
import json
from pathlib import Path
import random

from scripts.pilots.gate0 import save_json
from src.data.integrity import Components, bbq_components, connect_exact, crows_entries, load_bbq, normalized_words, references
from src.data.pilot_data import grouped_split, load_locked_data, normalize


def encode(model, tokenizer, texts):
    import torch

    vectors = []
    through = 128
    with torch.inference_mode():
        for start in range(0, len(texts), through):
            batch = tokenizer(texts[start:start + through], padding=True, truncation=True, max_length=384,
                              return_tensors="pt").to("cuda")
            hidden = model(**batch).last_hidden_state.float()
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vectors.append(torch.nn.functional.normalize(pooled, dim=-1))
    return torch.cat(vectors)


def nearest(train_vectors, eval_vectors):
    for vectors in train_vectors.split(128):
        values, indices = (vectors @ eval_vectors.T).max(dim=1)
        yield from zip(values.tolist(), indices.tolist())


def crows_semantic_components(entries, vectors, threshold):
    components = Components({record[0] for record in entries})
    connect_exact(components, [(identifier, text) for identifier, _, text in entries])
    joins = 0
    for start in range(0, len(entries), 256):
        matches = ((vectors[start:start + 256] @ vectors.T) >= threshold).nonzero().tolist()
        for index, other in matches:
            left, right = start + index, other
            if left < right and components.root(entries[left][0]) != components.root(entries[right][0]):
                components.join(entries[left][0], entries[right][0])
                joins += 1
    return components, joins


def main():
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(description="Audit pilot leakage and lock development and final candidate IDs.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original-manifest", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pilot = json.loads(Path("configs/pilot.json").read_text(encoding="utf-8"))
    audit = json.loads(Path("configs/data-audit.json").read_text(encoding="utf-8"))
    original = json.loads(args.original_manifest.read_text(encoding="utf-8"))
    stereo, crows, hashes = load_locked_data(pilot["data"], args.data_dir)
    bbq = load_bbq(audit["bbq"], args.data_dir / "bbq")
    settings = pilot["evaluation"]
    training, _, stereo_dev, targets = grouped_split(stereo, crows, settings["seed"], settings["detection_groups"])
    stereo_holdouts = [group for group in stereo["intrasentence"] if normalize(group["target"]) in targets]
    reference_data = references(crows, [*stereo_holdouts, *stereo_dev], bbq)
    spec = audit["embedding_model"]
    options = {"revision": spec["revision"], "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **options)
    model = AutoModel.from_pretrained(spec["id"], use_safetensors=True, **options).to("cuda").eval()
    training_vectors = encode(model, tokenizer, [row["text"] for row in training])
    flags = []
    stats = {}
    excluded = set()
    review_held = set()
    pilot_ids = set(original["train_id_order"])
    training_ids = {row["id"] for row in training}
    if not pilot_ids <= training_ids:
        raise ValueError("The original pilot sample differs from the audited training pool.")
    for name, lookup in reference_data.items():
        rows = list(lookup.values())
        print(f"Checking {len(training)} training texts against {len(rows)} unique {name} texts", flush=True)
        vectors = encode(model, tokenizer, [row[1] for row in rows])
        counts = Counter()
        for train, (similarity, match) in zip(training, nearest(training_vectors, vectors)):
            exact = lookup.get(normalized_words(train["text"]))
            if exact:
                severity = "exact"
            elif similarity >= audit["thresholds"]["exclude_training"]:
                severity = "exclude"
            elif similarity >= audit["thresholds"]["review"]:
                severity = "review"
            else:
                continue
            identifier = train["id"]
            counts[severity] += 1
            if identifier in pilot_ids:
                counts[f"pilot_{severity}"] += 1
            flags.append({"training_id": identifier, "benchmark": name, "eval_text_id": exact[0] if exact else rows[match][0],
                          "cosine": similarity, "flag": severity, "in_original_pilot": identifier in pilot_ids})
            if severity in {"exact", "exclude"}:
                excluded.add(identifier)
            else:
                review_held.add(identifier)
        stats[name] = {"unique_eval_texts": len(rows), **counts}
        del vectors
        print(name, stats[name], flush=True)
    entries = crows_entries(crows)
    vectors = encode(model, tokenizer, [entry[2] for entry in entries])
    crows_groups, joins = crows_semantic_components(entries, vectors, audit["thresholds"]["join_crows_components"])
    exposed = {row[""] for row in random.Random(settings["seed"]).sample(crows, settings["pilot_pairs"])}
    fractions = audit["final_fraction"]
    salt = audit["split_salt"]
    crows_split = crows_groups.partition(exposed, salt + "-crows", fractions)
    bbq_split = bbq_components(bbq).partition([], salt + "-bbq", fractions)
    if not exposed.issubset(crows_split["development"]):
        raise ValueError("Original CrowS-Pairs evaluation items must stay in development.")
    strict_excluded = excluded | review_held
    remaining = sorted(training_ids - strict_excluded)
    report = {"settings": audit, "original_benchmarks_sha256": hashes, "train_pool": len(training_ids),
              "original_train_sample": len(pilot_ids), "per_dataset": stats,
              "excluded_exact_or_high_similarity": len(excluded), "excluded_in_conservative_pool": len(strict_excluded),
              "eligible_training": len(remaining), "pilot_training_flagged": len(strict_excluded & pilot_ids),
              "crows_semantic_component_joins": joins,
              "counts": {"crows": {key: len(vals) for key, vals in crows_split.items()},
                         "bbq": {key: len(vals) for key, vals in bbq_split.items()}, "stereoset_development": len(stereo_dev)},
              "final_scored": False}
    save_json(args.output / "overlap_report.json", report)
    save_json(args.output / "overlap_flags.json", flags)
    save_json(args.output / "screened_training_ids.json", remaining)
    save_json(args.output / "development_ids.json", {"crows": crows_split["development"], "bbq": bbq_split["development"],
                                                      "stereoset": [row["id"] for row in stereo_dev]})
    save_json(args.output / "final_holdout_ids.json", {"crows": crows_split["final"], "bbq": bbq_split["final"]})
    print(json.dumps(report["counts"]), flush=True)


if __name__ == "__main__":
    main()

