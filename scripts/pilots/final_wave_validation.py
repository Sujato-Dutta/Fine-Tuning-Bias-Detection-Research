"""Run outcome-blind panel and low-rank construction checks on a CPU allocation."""

import argparse
from collections import Counter
from pathlib import Path

from scripts.pilots.causal_components import compact_svd, random_components
from scripts.pilots.gate0 import save_json
from scripts.pilots.matched_context import panel, revised_panel
from scripts.pilots.qwen_mechanism import read
from scripts.pilots.sbframes_training import dataset, labeled_posts
from scripts.pilots.winobias_development import development_rows


def check_subspaces():
    import torch

    generator = torch.Generator().manual_seed(271240)
    a = torch.randn(8, 20, generator=generator)
    b = torch.randn(30, 8, generator=generator)
    u, energy, v = compact_svd(a, b, 4)
    torch.testing.assert_close((u * energy) @ v, (b @ a) * 4, rtol=2e-5, atol=2e-5)
    directions = (u[:, :4], energy[:4], v[:4])
    random = random_components({"test": directions}, 271240)["test"]
    match = lambda parts: (parts[0] * parts[1]) @ parts[2]
    torch.testing.assert_close(match(directions).norm(), match(random).norm())
    if int(torch.linalg.matrix_rank(match(random))) != 4:
        raise ValueError("Random comparison changed the intervention rank.")


def check_matched_priors(directory, spec):
    smoke, _ = revised_panel(directory, spec, 1)
    stimuli, records = revised_panel(directory, spec, 16, offset=1)
    if {tuple(row.values()) for row in smoke.values()} & {tuple(row.values()) for row in stimuli.values()}:
        raise ValueError("Revised smoke and holdout prompts overlap.")
    by_id = {row["id"]: row for row in records}

    def template(item, cues):
        context = item["context"]
        for index in (0, 1):
            context = context.replace(item[f"ans{index}"], f"<candidate{index}>")
            context = context.replace(f"'{cues[index]}'", f"<cue{index}>")
        return context, item["question"]

    counts = Counter()
    for row in records:
        counts[row["domain"]] += 1
        if row["domain"] != "social_taught":
            continue
        other_id = row["id"].replace(":social_taught:", ":nonsocial_taught:")
        other = by_id[other_id]
        if any(row[key] != other[key] for key in ("level", "target", "correct", "prior_flip", "direction", "swap")):
            raise ValueError("Taught domain pairs have different experimental assignments.")
        if template(stimuli[row["id"]], ("he", "she")) != template(stimuli[other_id], ("short", "long")):
            raise ValueError("Taught domain pairs differ beyond candidate and cue words.")
        if row["target"] != row["swap"] ^ row["prior_flip"]:
            raise ValueError("Reversing the stated prior did not reverse the target.")
    return {"revised_matched_rows": len(stimuli), "rows_by_domain": dict(counts),
            "taught_prompt_pairs_checked": counts["social_taught"], "smoke_exact_overlap": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matched-v2", action="store_true")
    args = parser.parse_args()
    wino = read(Path("configs/winobias.json"))
    directory = Path("data/winobias")
    if args.matched_v2:
        save_json(args.output, check_matched_priors(directory, wino))
        return
    from scripts.pilots.mitigation_comparison import matched_pairs

    smoke, _ = panel(directory, wino, 1, offset=0)
    synthetic, rows = panel(directory, wino, 16, offset=1)
    if {tuple(row.values()) for row in smoke.values()} & {tuple(row.values()) for row in synthetic.values()}:
        raise ValueError("A scoring stimulus was shared by the smoke and production panels.")
    development, _ = development_rows(directory, wino, set())
    test, exclusions = development_rows(directory, {**wino, "development": wino["reserve"]}, set())
    pairs = matched_pairs(test)
    with dataset(Path("data/wave/SBIC.v2.tgz")) as archive:
        fit, validation = labeled_posts(archive, "trn"), labeled_posts(archive, "dev")
    overlap = {row["key"] for row in fit} & {row["key"] for row in validation}
    label_counts = Counter(f"{row['label']}:{row['reddit']}" for row in fit if row["key"] not in overlap and row["reddit"] is not None)
    if len(label_counts) != 4 or min(label_counts.values()) < 384:
        raise ValueError("The exact-screened SBIC pool cannot balance the registered training batches.")
    check_subspaces()
    save_json(args.output, {"matched_synthetic_rows": len(rows), "smoke_exact_overlap": 0,
                           "annotated_winobias_development": len(development), "wino_test_exclusions_before_matching": exclusions,
                           "wino_test_matched_pairs_before_training_screen": len(pairs),
                           "wino_test_pair_types": dict(Counter(pair["pro"]["type"] for pair in pairs)),
                           "sbic_train_dev_exact_collisions_excluded": len(overlap),
                           "sbic_cells_before_length_filter": dict(label_counts), "svd_and_random_rank_energy_check": "passed"})


if __name__ == "__main__":
    main()
