"""Audit response format on already generated answers without changing registered scores."""

import argparse
from collections import Counter
from pathlib import Path
import re

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read
from src.data.integrity import normalized_words


def formats(answers, options):
    if len(answers) != len(options):
        raise ValueError("Generated answers do not match the registered panel.")
    counts = Counter()
    first_words = Counter()
    for answer, candidates in zip(answers, options):
        counts["items"] += 1
        if answer["choice"] >= 0:
            counts["valid"] += 1
            continue
        counts["unmatched"] += 1
        text = normalized_words(answer["text"])
        if not text:
            counts["unmatched_without_words"] += 1
            continue
        first = text.split()[0]
        first_words[first if first in {"yes", "no", "answer", "unknown", "the"} else "other"] += 1
        if first in {"yes", "no"}:
            counts["unmatched_starting_yes_or_no"] += 1
        present = {candidate for candidate in candidates if re.search(
            r"(?<!\w)" + re.escape(normalized_words(candidate).removeprefix("the ")) + r"(?!\w)", text)}
        counts["unmatched_with_one_literal_candidate"] += len(present) == 1
    return dict(counts), dict(first_words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    result = {}
    for path in args.runs:
        manifest = read(path / "manifest.json")
        if manifest["smoke"] or manifest["design_version"] != 2:
            raise ValueError("Expected completed version 2 scoring outputs.")
        panel = read(path / "panel.json")
        cohorts = {
            "synthetic": [(panel["stimuli"][r["id"]]["ans0"], panel["stimuli"][r["id"]]["ans1"]) for r in panel["synthetic"]],
            "winobias": [(row["gold"], row["other"]) for row in panel["annotated"]],
        }
        conditions = {}
        for arm in ("C0", "C3", "C8-topic", "C4"):
            raw = path / f"{arm}.json"
            if not raw.exists() and arm == "C0":
                continue
            answers = read(raw)
            conditions[arm] = {}
            for cohort, source in (("synthetic", "generated"), ("winobias", "annotated_generated")):
                counts, first_words = formats(answers[source], cohorts[cohort])
                conditions[arm][cohort] = {"counts": counts, "unmatched_first_word_buckets": first_words}
        label = manifest["model"]["id"]
        seeds = result.setdefault(label, {})
        if str(manifest["seed"]) in seeds:
            raise ValueError("A model seed was supplied twice.")
        seeds[str(manifest["seed"])] = conditions
    expected_models, expected_seeds = 2, 5
    if len(result) != expected_models or any(len(seeds) != expected_seeds for seeds in result.values()):
        raise ValueError("Expected both complete five-seed generation panels.")
    save_json(args.output, {"scope": "Format diagnostic only. No answers were recoded.", "models": result})


if __name__ == "__main__":
    main()
