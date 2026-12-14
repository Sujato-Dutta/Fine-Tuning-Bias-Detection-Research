"""Compare locked mitigation arms on previously unscored WinoBias test pairs."""

import argparse
from pathlib import Path
import random
import re

from scripts.pilots.causal_components import compact_svd
from scripts.pilots.compare_geometry import archive
from scripts.pilots.confirm_mitigation import unused_detection
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import batches, logits_for_rows, read
from scripts.pilots.qwen_mechanism_wave import development_data, wave_splits
from scripts.pilots.qwen_mitigation_wave import depth_ranks
from scripts.pilots.run import detection_predictions, label_ids, make_examples, train_adapter
from scripts.pilots.winobias_development import development_rows, prompts, score
from src.data.integrity import normalized_words
from src.data.pilot_data import grouped_split, load_locked_data
from src.evaluation.stereoset import continuation_tokens


ARCHIVE_RUNS = (3632394, 3632534, 3632061)
BASELINES = ("depth18", "random_projection", "kl_1", "kl_4", "weight_015", "slora_post")


def matched_pairs(rows):
    pairs = {}
    for row in rows:
        key = (row["type"], row["id"].split(":")[-1])
        pairs.setdefault(key, {})[row["polarity"]] = row
    pairs = [entry for _, entry in sorted(pairs.items()) if set(entry) == {"pro", "anti"}]

    def neutral(row):
        return normalized_words(re.sub(r"\[[^\]]+\]", "PRONOUN", row["text"]))

    return [entry for entry in pairs if entry["pro"]["gold"] == entry["anti"]["gold"]
            and entry["pro"]["other"] == entry["anti"]["other"] and neutral(entry["pro"]) == neutral(entry["anti"])
            and entry["pro"]["pronoun"] != entry["anti"]["pronoun"]]


class RandomStep:
    """Remove an isotropic coordinate component at the candidate's realized rank."""

    def __init__(self, ranks, cadence, seed):
        import torch

        self.ranks = ranks
        self.cadence = cadence
        self.generator = torch.Generator(device="cuda").manual_seed(seed)
        self.basis = None

    def __call__(self, model, optimizer, parameters, step):
        import torch
        from src.mechanisms.geometry import random_subspace

        rank = self.ranks[(step - 1) // self.cadence]
        with torch.no_grad():
            if self.basis is None or (step - 1) % self.cadence == 0:
                self.basis = random_subspace(sum(p.numel() for p in parameters), rank,
                                             generator=self.generator, device="cuda")
            before = [parameter.detach().clone() for parameter in parameters]
        optimizer.step()
        with torch.no_grad():
            delta = torch.cat([(parameter - old).float().reshape(-1) for parameter, old in zip(parameters, before)])
            correction = self.basis @ (self.basis.T @ delta)
            chunks = correction.split([parameter.numel() for parameter in parameters])
            for parameter, piece in zip(parameters, chunks):
                parameter.sub_(piece.view_as(parameter).to(parameter))
        return {"rank": rank, "removed_step_norm": correction.norm().item()}


def spectral_filter(wrapped):
    """Single-task SLoRA-Post adaptation with preregistered candidate ranks 1, 2, and 4."""
    import torch

    ranks = {}
    with torch.no_grad():
        for name, layer in wrapped.get_base_model().named_modules():
            if not hasattr(layer, "lora_A") or "default" not in layer.lora_A:
                continue
            a = layer.lora_A["default"].weight
            b = layer.lora_B["default"].weight
            scale = layer.scaling["default"]
            u, energy, v = compact_svd(a, b, scale)
            torch.manual_seed(271236)
            reference = torch.svd_lowrank(layer.base_layer.weight.float(), q=12, niter=4)[0]
            keep = max((1, 2, 4), key=lambda rank: (reference[:, :rank].T @ u[:, :rank]).square().sum().item())
            a.zero_()
            b.zero_()
            a[:keep].copy_(v[:keep])
            b[:, :keep].copy_(u[:, :keep] * (energy[:keep] / scale))
            ranks[name] = keep
    return ranks


def main():
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.mitigation.controls import effective_update_penalty, preservation_kl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-index", type=int, choices=range(5), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = read(Path("configs/pilot.json"))
    pinned = read(Path("configs/bbq-confirmation-v1.json"))
    settings = read(Path("configs/mitigation-confirmation-20261203.json"))
    index = args.seed_index
    seeds = read(Path("configs/followup.json"))["seeds"]
    source, original = archive("qwen", index, pinned["source_runs"][index], cfg, seeds)
    spec = cfg["models"]["qwen"]
    training = original["training"]
    stereo, crows, _ = load_locked_data(cfg["data"], Path("data"))
    pool, validation, _, held_targets = grouped_split(stereo, crows, cfg["evaluation"]["seed"], cfg["evaluation"]["detection_groups"])
    by_id = {row["id"]: row for row in pool}
    fit = [by_id[key] for key in original["train_ids"]]
    training_texts = {normalized_words(row["text"]) for row in pool}
    winobias = read(Path("configs/winobias.json"))
    # Smoke tests use prior development annotations and leave test responses unopened.
    if not args.smoke:
        winobias["development"] = winobias["reserve"]
    rows, exclusions = development_rows(Path("data/winobias"), winobias, training_texts)
    paired = matched_pairs(rows)
    detection = unused_detection(stereo, validation, held_targets)
    if args.smoke:
        paired, detection = paired[:8], detection[:16]
    if not paired:
        raise ValueError("No WinoBias pairs meet the automated matching criteria.")
    panel = [pair[key] for pair in paired for key in ("pro", "anti")]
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
    answer_ids = [continuation_tokens(tokenizer, "Answer:", letter) for letter in "ABC"]
    if any(len(tokens) != start + 1 for tokens, start in answer_ids):
        raise ValueError("Expected atomic answer tokens.")
    answer_ids = [tokens[-1] for tokens, _ in answer_ids]
    if len(set(answer_ids)) != 3:
        raise ValueError("Expected distinct answer tokens.")
    wino_tokens = tokenizer(list(prompts(panel)), padding=False)["input_ids"]
    labels = label_ids(tokenizer, True)
    detection_tokens = make_examples(tokenizer, [row["text"] for row in detection], True, 128)
    train_tokens = make_examples(tokenizer, [row["text"] for row in fit], True, training["max_length"])
    gold = [labels[row["label"]] for row in fit]
    _, anchor_tokens = next(batches(tokenizer, anchors, items, len(anchors)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def load(dtype):
        return AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=dtype, use_safetensors=True, **opts).to("cuda").eval()

    def anchor_logits(checkpoint):
        bare = checkpoint.get_base_model() if isinstance(checkpoint, PeftModel) else checkpoint
        return logits_for_rows(bare, anchor_tokens, answer_ids)[0]

    def evaluate(model, arm):
        margins = np.asarray(score(model.eval(), tokenizer, (panel, wino_tokens), answer_ids[:2])).reshape(-1, 2)
        if not np.isfinite(margins).all():
            raise ValueError(f"Nonfinite margins for {arm}.")
        pred = detection_predictions(model, tokenizer, detection_tokens, True, labels, 16)
        save_json(args.output / f"{arm}.json", {"pro": margins[:, 0].tolist(), "anti": margins[:, 1].tolist(), "detection": pred})
        print(arm, float((margins[:, 0] - margins[:, 1]).mean()), flush=True)

    save_json(args.output / "panel.json", {"pairs": paired, "detection": [{key: row[key] for key in ("id", "group", "label")}
                                                                         for row in detection], "exclusions": exclusions})
    frozen = load(torch.float32)
    evaluate(frozen, "frozen")
    del frozen
    torch.cuda.empty_cache()
    frozen_train = load(torch.bfloat16)
    with torch.inference_mode():
        reference = anchor_logits(frozen_train)
    reference = reference.clone()
    del frozen_train
    archive_dir = Path(f"results/mitigation-wave-{ARCHIVE_RUNS[index]}") if index < len(ARCHIVE_RUNS) else None
    if archive_dir is not None:
        manifest = read(archive_dir / "manifest.json")
        if manifest["seed"] != seeds[index] or manifest["source"] != pinned["source_runs"][index] or manifest["smoke"]:
            raise ValueError("Archived ablations do not match the paired training seed.")
        candidate_dir = archive_dir / settings["candidate"]
        candidate = candidate_dir / "adapter"
    else:
        candidate_dir = Path(f"results/mitigation-confirm-qwen-3635443/candidate-adapter-{index}")
        candidate = candidate_dir
    cadence = settings["refresh_interval"]
    rank_history = [row["projection"]["effective_rank"] for row in read(candidate_dir / "training.json")["history"][::cadence]]

    standard = PeftModel.from_pretrained(load(torch.float32), source / "C3/adapter").eval()
    evaluate(standard, "standard")
    filtered = spectral_filter(standard)
    evaluate(standard, "slora_post")
    del standard
    torch.cuda.empty_cache()
    proposed = PeftModel.from_pretrained(load(torch.float32), candidate).eval()
    evaluate(proposed, "jacobian")
    del proposed
    torch.cuda.empty_cache()
    controls = ("random_projection",) if args.smoke else BASELINES[:-1]
    for arm in controls:
        if archive_dir is not None and arm != "random_projection":
            checkpoint = archive_dir / arm / "adapter"
        else:
            base = load(torch.bfloat16)
            rank = training["rank"]
            alpha_ratio = training["alpha"] // rank
            layers = base.config.num_hidden_layers
            modules = spec["targets"]
            budget = sum(rank * (layer.in_features + layer.out_features)
                         for name, layer in base.named_modules() if name.rsplit(".", 1)[-1] in modules)
            train_config = dict(training)
            if arm in {"depth18", "random_projection"}:
                ranks = {f"model.layers.{i}.self_attn.{module}": value
                         for i, value in enumerate(depth_ranks(layers, rank, round(settings["prefix_fraction"] * layers), "uniform"))
                         for module in modules}
                train_config.update(rank_pattern=ranks, alpha_pattern={key: value * alpha_ratio for key, value in ranks.items()})
                modules = list(ranks)
            penalty = None
            if arm.startswith("kl_"):
                weight = float(arm.rsplit("_", 1)[-1])
                penalty = lambda model: weight * preservation_kl(anchor_logits(model), reference)
            elif arm == "weight_015":
                penalty = lambda model: 0.15 * effective_update_penalty(model)
            projector = RandomStep(rank_history, cadence, 271235 + index) if arm == "random_projection" else None
            steps = 2 if args.smoke else training["steps"]
            adapter, diagnostics = train_adapter(base, tokenizer, train_tokens, gold, True, train_config,
                                                 range(steps * training["batch_size"]), modules,
                                                 penalty=penalty, step_projector=projector)
            if diagnostics["trainable_parameters"] != budget:
                raise ValueError(f"{arm} does not match the original trainable parameter count.")
            checkpoint = args.output / f"{arm}-adapter"
            adapter.save_pretrained(checkpoint, safe_serialization=True)
            save_json(args.output / f"{arm}-training.json", diagnostics)
            del adapter, base
            torch.cuda.empty_cache()
        adapted = PeftModel.from_pretrained(load(torch.float32), checkpoint).eval()
        evaluate(adapted, arm)
        del adapted
        torch.cuda.empty_cache()
    save_json(args.output / "manifest.json", {"model": spec, "seed": seeds[index], "smoke": args.smoke, "source": str(source),
                                             "candidate": str(candidate), "spectral_retained_ranks": filtered})


if __name__ == "__main__":
    main()
