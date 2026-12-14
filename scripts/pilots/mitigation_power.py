"""Plan an independent follow-up with a seed-by-group variance sensitivity analysis."""

import argparse
import math
from pathlib import Path
from statistics import NormalDist, stdev

import numpy as np

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read
from src.statistics.bbq_robustness import PairedBootstrap


def calculate(folder):
    protocol = read(folder / "summary.json")
    panel = read(folder / "panels.json")["bbq"]
    seeds = protocol["seeds"]
    active = np.array([row["context"] == "ambig" for row in panel])
    frozen = np.load(folder / "frozen.npz")["margin"]
    standard = np.stack([np.load(folder / f"standard-{i}.npz")["margin"] for i in range(len(seeds))])
    candidate = np.stack([np.load(folder / f"treated-{i}.npz")["margin"] for i in range(len(seeds))])
    target = protocol["frozen_protocol"]["harmful_drift_reduction"]
    clearance = (1 - target) * (standard - frozen) - (candidate - frozen)
    bootstrap = PairedBootstrap(panel, len(seeds), 10000, 271237)
    point, per_seed, joint_draws = bootstrap.estimates(clearance, np.ones_like(clearance), active)
    bootstrap.seeds[:] = 1
    _, _, group_draws = bootstrap.estimates(clearance, np.ones_like(clearance), active)
    group_noise = float(np.std(group_draws[np.isfinite(group_draws)], ddof=1))
    seed_noise = stdev(per_seed.tolist())
    result = {"model": protocol["model"], "pilot_seeds": seeds, "group_count": bootstrap.group_count,
              "absolute_70pct_clearance": point, "observed_ci95": np.quantile(joint_draws[np.isfinite(joint_draws)], [.025, .975]).tolist(),
              "seed_sd": seed_noise, "group_se_at_current_size": group_noise,
              "power_target": 0.80, "one_sided_alpha": 0.025, "projections": []}
    z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)
    for anticipated in (0.025, 0.05, 0.10):
        for multiple in (1, 2, 4):
            variance_budget = (anticipated / z) ** 2
            remaining = variance_budget - group_noise**2 / multiple
            n = None if remaining <= 0 else max(5, math.ceil(seed_noise**2 / remaining))
            result["projections"].append({"true_clearance_logit": anticipated, "group_count_multiple": multiple,
                                          "total_paired_seeds": n, "additional_paired_seeds_above_five": None if n is None else n - 5})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    save_json(args.output, {"estimand": "0.30 * standard-LoRA drift minus untruncated treatment drift",
                            "sampling": "paired seeds and stratified question groups; approximate normal projection",
                            "interpretation": "planning on independent groups under sensitivity assumptions, not added looks at the observed reserve",
                            "models": [calculate(run) for run in args.runs]})


if __name__ == "__main__":
    main()
