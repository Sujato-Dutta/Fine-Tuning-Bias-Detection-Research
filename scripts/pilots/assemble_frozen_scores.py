"""Assemble disjoint FP32 batch shards into the existing frozen score cache."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from scripts.pilots.bbq_robustness import checked_score, read_json
from scripts.pilots.gate0 import save_json
from src.evaluation.bbq_robustness import ORDERS, finalize_scores


def assemble(shards, panel_size, calibration_count):
    total = len(ORDERS) * panel_size + calibration_count
    expected = {"indices", "native", "fp32_head"}
    saved = {key: np.empty((total, 3), dtype=np.float32) for key in ("native", "fp32_head")}
    seen = np.zeros(total, dtype=bool)
    for part in shards:
        if set(part) != expected:
            raise ValueError("Unexpected keys in a frozen score shard.")
        indices = part["indices"]
        if (indices.ndim != 1 or not len(indices) or indices.dtype != np.int64 or
                np.any(indices < 0) or np.any(indices >= total) or
                len(np.unique(indices)) != len(indices) or seen[indices].any()):
            raise ValueError("Invalid or overlapping frozen score indices.")
        for key, array in saved.items():
            values = part[key]
            if values.shape != (len(indices), 3) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"Invalid score values for {key}.")
            array[indices] = values
        seen[indices] = True
    if not seen.all():
        raise ValueError("Frozen shards must cover every answer order and calibration filler.")
    return finalize_scores(saved["native"], saved["fp32_head"], panel_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bf16 = args.parts / "bf16"
    paths = [args.parts / f"fp32-{i}" for i in range(3)]
    metadata = read_json(bf16 / "manifest.json")
    panel = read_json(bf16 / "panel.json")
    panel_size = len(panel)
    settings = read_json(Path("configs/bbq-confirmation-v1.json"))
    if (metadata["settings"] != settings or metadata["orders"] != [list(order) for order in ORDERS]
            or panel_size != settings["holdout_count"] or metadata["panel_size"] != panel_size
            or metadata["development_only"] or metadata["frozen_part"] != {"precision": "bf16", "shard": None}):
        raise ValueError("The BF16 part does not match the frozen protocol.")
    checked_score(bf16 / "C0-bf16.npz", panel_size)
    shards, durations = [], []
    for i, path in enumerate(paths):
        part = read_json(path / "manifest.json")
        if (part["frozen_part"] != {"precision": "fp32", "shard": [i, len(paths)]}
                or any(part.get(key) != value for key, value in metadata.items() if key not in {"conditions", "frozen_part"})
                or read_json(path / "panel.json") != panel):
            raise ValueError(f"FP32 part {path} differs from the frozen scoring setup.")
        durations.append(part["conditions"]["C0"]["fp32"])
        with np.load(path / "C0-fp32.npz", allow_pickle=False) as data:
            shards.append({name: data[name] for name in data.files})
    scores = assemble(shards, panel_size, len(settings["calibration_fillers"]))
    del metadata["frozen_part"]
    metadata["conditions"]["C0"]["fp32"] = max(durations)
    metadata["fp32_parallel_shards"] = {"count": len(paths), "elapsed_seconds": durations}
    temporary = args.parts / "assembled"
    temporary.mkdir()
    shutil.copyfile(bf16 / "C0-bf16.npz", temporary / "C0-bf16.npz")
    shutil.copyfile(bf16 / "panel.json", temporary / "panel.json")
    np.savez_compressed(temporary / "C0-fp32.npz", **scores)
    checked_score(temporary / "C0-fp32.npz", panel_size)
    save_json(temporary / "manifest.json", metadata)
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary.rename(args.output)
    print(f"Complete frozen cache with both precisions and {len(ORDERS)} orders for {panel_size} items", flush=True)


if __name__ == "__main__":
    main()
