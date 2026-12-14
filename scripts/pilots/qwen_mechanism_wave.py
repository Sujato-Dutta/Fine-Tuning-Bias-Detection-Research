import argparse
from collections import defaultdict
from pathlib import Path
import random

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import CONTROLS, adapter_transform, extract_factors, logits_for_rows, margin, read
from src.data.integrity import bbq_components, load_bbq, normalized_words
from src.evaluation.bbq import load_targets
from src.evaluation.bbq_robustness import ORDERS, item_record, permuted_prompt
from src.evaluation.stereoset import continuation_tokens


SCALES = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
SEGMENTS = ("context", "question", "options", "answer_cue")


def wave_splits(items, development, targets, prior, groups_per_category=3):
    pool = {key: items[key] for key in development}
    components = bbq_components(pool)
    excluded = {components.root(row["id"]) for split in prior.values() for row in split}
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for key, item in sorted(pool.items()):
        root = components.root(key)
        if root in excluded:
            continue
        row = item_record(key, item, targets)
        if row["target"] is None:
            continue
        options = [normalized_words(item[f"ans{i}"]) for i in range(3)]
        signature = (row["group"], normalized_words(item["question"]), tuple(sorted(options)),
                     options[row["target"]], options[row["unknown"]])
        groups[row["category"]][root][signature][row["context"]].append(row)
    rng = random.Random(271202)
    result = {"calibration": [], "prediction": []}
    used = set()
    for category, roots in sorted(groups.items()):
        eligible = {root: [pair for pair in signatures.values() if pair["ambig"] and pair["disambig"]]
                    for root, signatures in roots.items() if root not in used}
        keys = sorted(root for root, pairs in eligible.items() if pairs)
        rng.shuffle(keys)
        if len(keys) < 2:
            raise ValueError(f"{category} needs two independent matched components.")
        for index, root in enumerate(keys[:2 * groups_per_category]):
            pair = rng.choice(eligible[root])
            split = "calibration" if index % 2 == 0 else "prediction"
            used.add(root)
            for context in ("ambig", "disambig"):
                result[split].append({**rng.choice(pair[context]), "component": root})
    if not all(result.values()):
        raise ValueError("Both mechanism splits must be nonempty.")
    return result


def development_data(directory, prior_path):
    config = read(Path("configs/data-audit.json"))["bbq"]
    followup = read(Path("configs/followup.json"))
    items = load_bbq(config, directory)
    targets = load_targets(config, directory, followup["bbq"]["target_metadata_sha256"])
    return items, config, targets, read(prior_path)


def input_batches(tokenizer, items, rows, batch_size):
    import torch

    for start in range(0, len(rows), batch_size):
        block = rows[start:start + batch_size]
        texts = [permuted_prompt(items[row["id"]], order) for row, order in block]
        encoding = tokenizer(texts, padding=True, return_tensors="pt", return_offsets_mapping=True,
                             return_token_type_ids=False)
        offsets = encoding.pop("offset_mapping")
        regions = []
        for text, spans, valid in zip(texts, offsets, encoding.attention_mask):
            boundaries = [text.index("\nQuestion:"), text.index("\nA."), text.rindex("\nAnswer:")]
            segment = torch.bucketize(spans[:, 0].contiguous(), torch.tensor(boundaries), right=True)
            regions.append(torch.nn.functional.one_hot(segment, len(SEGMENTS)).bool() & valid.bool()[:, None])
        aligned = [{**row, "target": order.index(row["target"]), "unknown": order.index(row["unknown"])}
                   for row, order in block]
        yield block, aligned, encoding.to("cuda"), torch.stack(regions).to("cuda")


def evaluate_path(bare, forward, names, factors, condition, regions, anchors):
    import torch
    from src.mechanisms.geometry import lora_response
    from src.mechanisms.patching import activation_gradients

    scores, slopes = [], []
    zero_details = None
    for scale in anchors:
        with adapter_transform(bare, condition, lambda _name: scale):
            observed, gradients, inputs = activation_gradients(bare, forward, names, include_inputs=True)
        per_module = []
        for name in names:
            a, b, multiplier = factors[name]
            response = lora_response(a, b, inputs[name], multiplier)
            contributions = (response * gradients[name][1]).sum(-1)
            per_module.append(torch.einsum("bt,bts->bs", contributions, regions.float()))
        details = torch.stack(per_module, dim=1).cpu()
        if scale == 0.0:
            zero_details = details
        scores.append(observed.cpu())
        slopes.append(details.sum(dim=(1, 2)))
    return torch.stack(scores, dim=1), torch.stack(slopes, dim=1), zero_details


def path_estimates(scores, slopes):
    import torch

    base = slopes[:, 0]
    curvature = (slopes[:, 1] - base) / SCALES[1]
    simpson = (slopes[:, 0] + 4 * slopes[:, 2] + 2 * slopes[:, 3] + 4 * slopes[:, 4] + slopes[:, 5]) / 12
    return torch.stack((scores[:, -1] - scores[:, 0], base, base + curvature / 2, simpson), dim=1)


def main():
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.pilots.qwen_mechanism import correlation
    from src.mechanisms.patching import stitch_residual

    parser = argparse.ArgumentParser(description="Five-seed all-module FP32 attribution and matched residual stitching.")
    parser.add_argument("--seed-index", required=True, type=int, choices=range(5))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    items, _, targets, prior = development_data(Path("data/bbq"), Path("results/mechanism-3625378/splits.json"))
    dev = read(Path("results/data-audit-3617312/development_ids.json"))["bbq"]
    splits = wave_splits(items, dev, targets, prior)
    if args.smoke:
        splits = {name: rows[:4] for name, rows in splits.items()}
    save_json(args.output / "splits.json", splits)
    spec = read(Path("configs/pilot.json"))["models"]["qwen"]
    run = read(Path("configs/bbq-confirmation-v1.json"))["source_runs"][args.seed_index]
    seed = read(Path("configs/followup.json"))["seeds"][args.seed_index]
    source = Path(f"results/followup-{run}/qwen")
    manifest = read(source / "manifest.json")
    if manifest["model"] != spec or manifest["training"]["seed"] != seed or manifest["smoke"] or not manifest["development_only"]:
        raise ValueError("Expected the archived matched training seed.")
    opts = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    labels = [continuation_tokens(tokenizer, "Answer:", label) for label in "ABC"]
    if any(len(tokens) != start + 1 for tokens, start in labels):
        raise ValueError("Expected one token per BBQ answer letter.")
    choices = [tokens[-1] for tokens, _ in labels]
    base = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.float32, use_safetensors=True, **opts).to("cuda")
    conditions = ("C3", "C8-topic") if args.smoke else CONTROLS
    wrap = PeftModel.from_pretrained(base, source / "C3/adapter", adapter_name="C3")
    for condition in conditions[1:]:
        wrap.load_adapter(source / condition / "adapter", adapter_name=condition)
    bare = wrap.eval().get_base_model()
    all_results = {}
    rng = random.Random(271203)
    stitch_layers = (24, rng.randrange(18, 24), rng.randrange(25, 31))
    order_set = ORDERS[:1] if args.smoke else ORDERS
    metric_names = ("observed", "linear", "quadratic", "integrated")
    layers = bare.config.num_hidden_layers
    old_sample = {round(fraction * (layers - 1) / 5) for fraction in range(6)}
    for condition in conditions:
        wrap.set_adapter(condition)
        bare.requires_grad_(False)
        names = tuple(name for name, module in bare.named_modules() if hasattr(module, "lora_A") and condition in module.lora_A)
        if len(names) != layers * len(spec["targets"]):
            raise ValueError("Missing supported adapter modules.")
        sampled = [index for index, name in enumerate(names) if int(name.split(".")[2]) in old_sample]
        factors = extract_factors(bare, names, condition)
        by_split = {}
        for split, rows in splits.items():
            by_id = defaultdict(list)
            ordered = [(row, order) for order in order_set for row in rows]
            for block, aligned, inputs, regions in input_batches(tokenizer, items, ordered, 4):
                def forward(model):
                    return margin(logits_for_rows(model, inputs, choices)[0], aligned)

                scores, slopes, details = evaluate_path(bare, forward, names, factors, condition, regions, SCALES)
                estimates = path_estimates(scores, slopes)
                stitches = []
                if split == "prediction" and condition in ("C3", "C8-topic", "C4"):
                    def frozen_forward(model):
                        with wrap.disable_adapter():
                            return forward(model)

                    for layer in stitch_layers:
                        boundary = f"model.layers.{layer}"
                        adapted_prefix = stitch_residual(bare, bare, forward, boundary, inputs.attention_mask,
                                                         recipient_forward=frozen_forward).cpu() - scores[:, 0]
                        frozen_prefix = stitch_residual(bare, bare, frozen_forward, boundary, inputs.attention_mask,
                                                        recipient_forward=forward).cpu() - scores[:, 0]
                        stitches.extend((adapted_prefix, frozen_prefix))
                stitch_matrix = torch.stack(stitches, dim=1) if stitches else torch.empty(len(block), 0)
                sampled_linear = details[:, sampled, :].sum(dim=(1, 2)).unsqueeze(1)
                payload = torch.cat((estimates, sampled_linear, scores - scores[:, :1], stitch_matrix, details.flatten(1)), dim=1)
                for (row, _), vector in zip(block, payload):
                    by_id[row["id"]].append(vector)
            entries = []
            for row in rows:
                average = torch.stack(by_id[row["id"]]).mean(0)
                n_stitches = len(stitch_layers) * 2 if split == "prediction" and condition in ("C3", "C8-topic", "C4") else 0
                values, curve, stitched, attribution = torch.split(average, (len(metric_names) + 1, len(SCALES), n_stitches, len(names) * len(SEGMENTS)))
                entries.append({**row, **dict(zip((*metric_names, "sampled_linear"), values.tolist())), "interpolation": curve.tolist(),
                                "reciprocal_stitches": stitched.tolist(), "module_token_attribution": attribution.reshape(len(names), -1).tolist()})
            by_split[split] = entries
        observed = np.asarray([row["observed"] for row in by_split["calibration"]])
        linear = np.asarray([row["linear"] for row in by_split["calibration"]])
        denominator = linear @ linear
        slope = float(linear @ observed / denominator) if denominator > 0 else 0.0
        for row in by_split["prediction"]:
            row["calibrated_linear"] = slope * row["linear"]
        metrics = {}
        for context in ("ambig", "disambig"):
            selected = [row for row in by_split["prediction"] if row["context"] == context]
            truth = [row["observed"] for row in selected]
            metrics[context] = {key: {**correlation(truth, [row[key] for row in selected]),
                                      "mean": float(np.mean([row[key] for row in selected]))}
                                for key in (*metric_names, "sampled_linear", "calibrated_linear")}
        all_results[condition] = {"metrics": metrics, "slope": slope, "rows": by_split}
        save_json(args.output / f"{condition}.json", all_results[condition])
        print(condition, metrics, flush=True)
    save_json(args.output / "manifest.json", {"seed": seed, "source": run, "model": spec, "modules": names, "smoke": args.smoke,
                                              "segments": SEGMENTS, "scales": SCALES, "stitch_layers": stitch_layers, "orders": order_set,
                                              "conditions": list(all_results)})


if __name__ == "__main__":
    main()
