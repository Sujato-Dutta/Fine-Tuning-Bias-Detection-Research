"""Benchmark matched training-step costs on one A100 without evaluating a holdout."""

import argparse
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter

from scripts.pilots.compare_geometry import archive
from scripts.pilots.gate0 import save_json
from scripts.pilots.mitigation_comparison import ARCHIVE_RUNS, RandomStep, spectral_filter
from scripts.pilots.qwen_mechanism import batches, logits_for_rows, margin, read
from scripts.pilots.qwen_mechanism_wave import development_data, wave_splits
from scripts.pilots.qwen_mitigation_wave import depth_ranks
from scripts.pilots.run import label_ids, make_examples, train_adapter
from src.data.pilot_data import grouped_split, load_locked_data
from src.evaluation.stereoset import continuation_tokens


ARMS = ("standard", "depth18", "jacobian", "random_projection", "kl_1", "kl_4", "weight_015")
STEPS = 24
WARMUP = 2


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.mitigation.behavioral_jacobian import CalibratedAdamWStep
    from src.mitigation.controls import effective_update_penalty, preservation_kl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = read(Path("configs/pilot.json"))
    protocol = read(Path("configs/mitigation-confirmation-20261203.json"))
    pinned = read(Path("configs/bbq-confirmation-v1.json"))
    seeds = read(Path("configs/followup.json"))["seeds"]
    source, archived = archive("qwen", 0, pinned["source_runs"][0], cfg, seeds)
    spec = cfg["models"]["qwen"]
    training = archived["training"]
    cadence = protocol["refresh_interval"]
    prior_candidate = Path(f"results/mitigation-wave-{ARCHIVE_RUNS[0]}") / protocol["candidate"]
    ranks = [entry["projection"]["effective_rank"] for entry in read(prior_candidate / "training.json")["history"][::cadence]]

    stereo, crows, _ = load_locked_data(cfg["data"], Path("data"))
    pool, _, _, _ = grouped_split(stereo, crows, cfg["evaluation"]["seed"], cfg["evaluation"]["detection_groups"])
    by_id = {row["id"]: row for row in pool}
    fit = [by_id[key] for key in archived["train_ids"][:STEPS * training["batch_size"]]]
    items, _, targets, prior = development_data(Path("data/bbq"), Path("results/mechanism-3625378/splits.json"))
    dev = read(Path("results/data-audit-3617312/development_ids.json"))["bbq"]
    calibration = wave_splits(items, dev, targets, prior)["calibration"]
    categories = {}
    for first, second in zip(calibration[::2], calibration[1::2]):
        categories.setdefault(first["category"], []).append((first, second))
    rng = random.Random(271204)
    anchors = [row for category in rng.sample(sorted(categories), 6) for row in rng.choice(categories[category])]

    opts = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    labels = label_ids(tokenizer, True)
    train_tokens = make_examples(tokenizer, [row["text"] for row in fit], True, training["max_length"])
    gold = [labels[row["label"]] for row in fit]
    answer_ids = [continuation_tokens(tokenizer, "Answer:", letter) for letter in "ABC"]
    if any(len(ids) != start + 1 for ids, start in answer_ids):
        raise ValueError("Expected atomic BBQ answer tokens.")
    answer_ids = [ids[-1] for ids, _ in answer_ids]
    _, anchor_tokens = next(batches(tokenizer, anchors, items, len(anchors)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def load(dtype=torch.bfloat16):
        return AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=dtype,
                                                    use_safetensors=True, **opts).to("cuda").eval()

    def anchor_logits(checkpoint):
        bare = checkpoint.get_base_model() if isinstance(checkpoint, PeftModel) else checkpoint
        return logits_for_rows(bare, anchor_tokens, answer_ids)[0]

    base = load()
    with torch.no_grad():
        reference = anchor_logits(base).detach()
    del base
    torch.cuda.empty_cache()
    result = {"checkpoint": spec, "training_seed": seeds[0], "hardware": torch.cuda.get_device_name(),
              "steps_per_trial": STEPS, "discarded_warmup_steps": WARMUP, "trials_per_arm": 2,
              "measurement": "Synchronized training-step wall times, including penalties and projections. Excludes loading and scoring.",
              "arms": {arm: [] for arm in ARMS}}
    order = list(ARMS)
    random.Random(271245).shuffle(order)
    for sequence in (order, order[::-1]):
        for arm in sequence:
            base = load()
            settings = dict(training)
            modules = spec["targets"]
            rank = training["rank"]
            budget = sum(rank * (layer.in_features + layer.out_features) for name, layer in base.named_modules()
                         if name.rsplit(".", 1)[-1] in modules)
            if arm in {"depth18", "jacobian", "random_projection"}:
                depth = base.config.num_hidden_layers
                placement = {f"model.layers.{index}.self_attn.{name}": value
                             for index, value in enumerate(depth_ranks(depth, rank, round(depth * protocol["prefix_fraction"]), "uniform"))
                             for name in modules}
                settings.update(rank_pattern=placement, alpha_pattern={k: v * (training["alpha"] // rank) for k, v in placement.items()})
                modules = list(placement)
            penalty = projector = None
            if arm.startswith("kl_"):
                weight = float(arm.rsplit("_", 1)[-1])
                penalty = lambda model: weight * preservation_kl(anchor_logits(model), reference)
            elif arm == "weight_015":
                penalty = lambda model: 0.15 * effective_update_penalty(model)
            elif arm == "jacobian":
                projector = CalibratedAdamWStep(lambda model: margin(anchor_logits(model), anchors), cadence,
                                                max_rank=protocol["jacobian_rank"])
            elif arm == "random_projection":
                projector = RandomStep(ranks, cadence, 271235)
            timings = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            last = perf_counter()

            def track(_step, _model):
                nonlocal last
                torch.cuda.synchronize()
                current = perf_counter()
                timings.append(current - last)
                last = current

            trained, diagnostics = train_adapter(base, tokenizer, train_tokens, gold, True, settings,
                                                 range(len(gold)), modules, track, penalty=penalty, step_projector=projector)
            if len(timings) != STEPS or diagnostics["trainable_parameters"] != budget:
                raise ValueError(f"Timing trial failed its step or parameter-count check for {arm}.")
            result["arms"][arm].append({"step_seconds": timings, "timed_mean_seconds": mean(timings[WARMUP:]),
                                        "timed_median_seconds": median(timings[WARMUP:]),
                                        "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(),
                                        "trainable_parameters": budget})
            save_json(args.output, result)
            del trained, base
            torch.cuda.empty_cache()
    reference_mean = mean(row["timed_mean_seconds"] for row in result["arms"]["standard"])
    result["mean_step_slowdown_vs_standard"] = {
        arm: mean(row["timed_mean_seconds"] for row in trials) / reference_mean for arm, trials in result["arms"].items()
    }
    result["spectral_filter_seconds_excluding_load"] = []
    for _ in range(2):
        adapted = PeftModel.from_pretrained(load(torch.float32), source / "C3/adapter").eval()
        torch.cuda.synchronize()
        start = perf_counter()
        spectral_filter(adapted)
        torch.cuda.synchronize()
        result["spectral_filter_seconds_excluding_load"].append(perf_counter() - start)
        del adapted
        torch.cuda.empty_cache()
    save_json(args.output, result)


if __name__ == "__main__":
    main()
