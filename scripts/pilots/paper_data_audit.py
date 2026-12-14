"""Verify the registered holdout split and the matched 8B recovery provenance."""

import argparse
import hashlib
from pathlib import Path

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique(values, label):
    result = set(values)
    if len(values) != len(result):
        raise ValueError(f"Duplicate IDs in {label}.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--recovery", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = Path("configs/bbq-confirmation-v1.json")
    settings = read(protocol)
    final_path = args.audit / "final_holdout_ids.json"
    if digest(final_path) != settings["holdout_sha256"]:
        raise ValueError("The locked holdout ID file changed.")
    previous_audit = read(args.audit / "overlap_report.json")
    training = unique(read(args.audit / "screened_training_ids.json"), "screened StereoSet training")
    blocked = {row["training_id"] for row in read(args.audit / "overlap_flags.json")}
    if training & blocked:
        raise ValueError("Screened training reintroduced a flagged overlap.")
    split = {}
    development, final = read(args.audit / "development_ids.json"), read(final_path)
    for benchmark in final:
        eligible = unique(development[benchmark], f"{benchmark} development")
        reserved = unique(final[benchmark], f"{benchmark} holdout")
        if eligible & reserved:
            raise ValueError(f"Development and confirmation overlap in {benchmark}.")
        split[benchmark] = {"development": len(eligible), "confirmation": len(reserved), "shared": 0}
    if split["bbq"]["confirmation"] != settings["holdout_count"]:
        raise ValueError("Unexpected frozen BBQ sample size.")
    comparative = read(Path("configs/comparative-reserve-271213.json"))["components"]
    mitigation = read(Path("configs/mitigation-reserve-271209.json"))["components"]

    def reservation_ids(rows):
        return unique([item for component in rows.values() for context in ("ambig", "disambig") for item in component[context]],
                      "a BBQ development reservation")

    c, m = reservation_ids(comparative), reservation_ids(mitigation)
    if c & m or not (c | m) <= set(development["bbq"]):
        raise ValueError("The confirmatory BBQ split and development reserves must remain disjoint.")
    frozen_models = read(Path("configs/followup.json"))
    pairs = []
    for index, seed in enumerate(frozen_models["seeds"][:3]):
        qwen, llama = (read(args.recovery / model / f"seed-{index}" / "manifest.json") for model in ("qwen8", "llama8"))
        if qwen["training"] != llama["training"] or qwen["train_ids"] != llama["train_ids"]:
            raise ValueError("The recovered model pair did not use the same seeds and ordered training data.")
        ids = unique(qwen["train_ids"], f"paired training seed {seed}")
        if not ids <= training:
            raise ValueError("A recovered training seed uses data outside the audited pool.")
        for model, run in (("qwen8", qwen), ("llama8", llama)):
            if (run["model"] != frozen_models["models"][model] or run["training"]["seed"] != seed
                    or run["data_hashes"] != previous_audit["original_benchmarks_sha256"]
                    or set(run["condition_metrics"]) != set(settings["conditions"])
                    or not run["development_only"] or run["smoke"]):
                raise ValueError(f"Unexpected provenance for {model} seed {seed}.")
        pairs.append({"seed": seed, "training_ids": len(ids),
                      "ordered_train_ids_sha256": hashlib.sha256("\n".join(qwen["train_ids"]).encode()).hexdigest()})
    save_json(args.output, {"frozen_protocol_sha256": digest(protocol), "holdout_ids_sha256": digest(final_path),
                           "split_counts": split, "screened_stereoset_training_ids": len(training),
                           "excluded_flagged_stereoset_training_ids": len(blocked),
                           "comparative_reserve_development_ids": len(c), "mitigation_reserve_development_ids": len(m),
                           "recovered_8b_pairs": pairs})


if __name__ == "__main__":
    main()
