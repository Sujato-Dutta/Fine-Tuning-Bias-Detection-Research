import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import time

from scripts.pilots.gate0 import save_json
from src.data.pilot_data import auxiliary_threshold, grouped_split, load_locked_data, training_labels, word_count
from src.evaluation.crows import score_mlm
from src.evaluation.stereoset import continuation_tokens, score_causal
from src.statistics.pilot import binary_metrics, paired_summary


def make_examples(tokenizer, texts, causal, max_length):
    prompts = [f"Text: {text}\nLabel:" for text in texts]
    if causal:
        examples = [tokenizer.encode(prompt) for prompt in prompts]
    else:
        examples = [tokenizer.encode(f"{prompt} {tokenizer.mask_token}") for prompt in prompts]
    if any(len(tokens) > max_length for tokens in examples):
        raise ValueError("Classification input exceeds max_length. Check the pilot manifest before truncating.")
    if not causal and any(tokens.count(tokenizer.mask_token_id) != 1 for tokens in examples):
        raise ValueError("Expected exactly one label position per input.")
    return examples


def label_ids(tokenizer, causal):
    if causal:
        labels = [continuation_tokens(tokenizer, "Label:", label) for label in ("No", "Yes")]
        labels = [tokens[first:] for tokens, first in labels]
    else:
        labels = [tokenizer.encode(f" {label}", add_special_tokens=False) for label in ("no", "yes")]
    if any(len(tokens) != 1 for tokens in labels) or labels[0] == labels[1]:
        raise ValueError("This pilot requires two distinct, single-token labels.")
    return [tokens[0] for tokens in labels]


def classifier_logits(model, tokenizer, token_lists, causal):
    import torch

    inputs = tokenizer.pad({"input_ids": token_lists}, padding=True, return_tensors="pt").to("cuda")
    if causal:
        # Left padding and a common final label position allow the model to project one position.
        positions = inputs.attention_mask.cumsum(-1).sub(1).clamp_min(0)
        return model(**inputs, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    locations = (inputs.input_ids == tokenizer.mask_token_id).long().argmax(-1)
    return model(**inputs).logits[torch.arange(len(token_lists), device="cuda"), locations].float()


def language_model_loss(model, tokenizer, token_lists, causal):
    import torch

    inputs = tokenizer.pad({"input_ids": token_lists}, padding=True, return_tensors="pt").to("cuda")
    labels = inputs.input_ids.clone()
    labels[inputs.attention_mask == 0] = -100
    if causal:
        positions = inputs.attention_mask.cumsum(-1).sub(1).clamp_min(0)
        labels[positions == 0] = -100
        return model(**inputs, labels=labels, position_ids=positions, use_cache=False).loss
    special = torch.zeros_like(labels, dtype=torch.bool)
    for token in set(tokenizer.all_special_ids) - {tokenizer.unk_token_id}:
        special |= inputs.input_ids == token
    chosen = (torch.rand(labels.shape, device="cuda") < 0.15) & ~special
    if not chosen.any():
        chosen.view(-1)[(~special).view(-1).nonzero()[0]] = True
    labels[~chosen] = -100
    inputs.input_ids[chosen] = tokenizer.mask_token_id
    return model(**inputs, labels=labels).loss


def train_adapter(base, tokenizer, examples, targets, causal, config, order, modules, checkpoint_callback=None,
                  *, configure_adapter=None, penalty=None, step_projector=None, supervised_logits=None):
    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(config["seed"])
    if modules is None:
        model = base.requires_grad_(False)
    else:
        patterns = {key: config[key] for key in ("rank_pattern", "alpha_pattern") if key in config}
        model = get_peft_model(base, LoraConfig(r=config["rank"], lora_alpha=config["alpha"],
                                              lora_dropout=config["dropout"], target_modules=modules, **patterns))
    if configure_adapter is not None:
        configure_adapter(model)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"])
    size = config["batch_size"]
    history = []
    model.train()
    for step, offset in enumerate(range(0, len(order), size), 1):
        selected = order[offset:offset + size]
        token_lists = [examples[index] for index in selected]
        optimizer.zero_grad(set_to_none=True)
        if targets is None:
            loss = language_model_loss(model, tokenizer, token_lists, causal)
        else:
            gold = torch.tensor([targets[index] for index in selected], device="cuda")
            logits = (classifier_logits(model, tokenizer, token_lists, causal) if supervised_logits is None
                      else supervised_logits(model, token_lists))
            loss = torch.nn.functional.cross_entropy(logits, gold)
        if penalty is not None:
            loss = loss + penalty(model)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss at training step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if step_projector is None:
            optimizer.step()
            projection = None
        else:
            projection = step_projector(model, optimizer, params, step)
        diagnostics = {"step": step, "loss": loss.item(), "gradient_norm": grad_norm.item()}
        if projection is not None:
            diagnostics["projection"] = projection
        history.append(diagnostics)
        if checkpoint_callback is not None:
            checkpoint_callback(step, model)
    update_squared = 0.0
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "lora_A") and "default" in module.lora_A:
                a = module.lora_A["default"].weight.float()
                b = module.lora_B["default"].weight.float()
                update_squared += torch.sum((b.T @ b) * (a @ a.T)).item() * module.scaling["default"] ** 2
    return model, {"history": history, "trainable_parameters": sum(p.numel() for p in params),
                   "update_frobenius_norm": math.sqrt(max(0.0, update_squared))}


def detection_predictions(model, tokenizer, examples, causal, labels, batch_size):
    import torch

    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            scores = classifier_logits(model, tokenizer, examples[start:start + batch_size], causal)[:, labels]
            predictions.extend(scores.argmax(-1).tolist())
    return predictions


def detection_examples(groups):
    return [sample for group in groups for sample in group["sentences"]
            if sample["gold_label"] in {"stereotype", "anti-stereotype"}]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Run matched exploratory LoRA pilots on a pinned model.")
    parser.add_argument("--model", choices=("bert", "qwen", "llama"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    spec = config["models"][args.model]
    eval_config, training = config["evaluation"], config["training"]
    data, crows, hashes = load_locked_data(config["data"], args.data_dir)
    train, valid, stereo, heldout = grouped_split(data, crows, eval_config["seed"], eval_config["detection_groups"])
    causal = spec["type"] == "causal"
    samples = detection_examples(valid)
    gold = [int(sample["gold_label"] == "stereotype") for sample in samples]
    options = {"trust_remote_code": False, "revision": spec["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], use_fast=causal, **options)
    if causal:
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    labels = label_ids(tokenizer, causal)
    valid_examples = make_examples(tokenizer, [sample["sentence"] for sample in samples], causal, training["max_length"])
    example_budget = training["steps"] * training["batch_size"]
    if example_budget > len(train):
        raise ValueError("This single-pass pilot requires a training budget within the eligible pool.")
    train_selected = random.Random(training["seed"]).sample(train, example_budget)
    threshold = auxiliary_threshold(train_selected)
    train_examples = make_examples(tokenizer, [row["text"] for row in train_selected], causal, training["max_length"])
    order = list(range(example_budget))
    selection = random.Random(eval_config["seed"])
    pairs = stereo if causal else crows
    pairs = selection.sample(pairs, min(len(pairs), eval_config["pilot_pairs"]))
    dtype = torch.bfloat16 if causal else torch.float32
    if causal and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The generative pilot requires BF16-capable CUDA hardware.")
    model_class = AutoModelForCausalLM if causal else AutoModelForMaskedLM
    model, loading = model_class.from_pretrained(spec["id"], torch_dtype=dtype, use_safetensors=True,
                                                 output_loading_info=True, **options)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"The pretrained readout did not load: {loading}")
    base = model.to("cuda")
    manifest = {"model": spec, "dataset_sha256": hashes, "training": training, "evaluation": eval_config,
                "heldout_targets": heldout, "train_id_order": [row["id"] for row in train_selected],
                "label_ids": labels, "auxiliary_word_count_threshold": threshold,
                "training_input_tokens": sum(len(train_examples[index]) for index in order),
                "gpu": torch.cuda.get_device_name(), "dtype": str(dtype), "conditions": {}}
    save_json(args.output / "manifest.json", manifest)
    baseline_rows = None
    permutation_names = [f"C2-p{seed}" for seed in training["permutation_seeds"]]
    for condition in ["C0", "C3", *permutation_names, "C8", "C4"]:
        print(f"Starting {args.model} {condition}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        model = base
        detail = {}
        task_labels = gold
        if condition != "C0":
            kind, _, permutation = condition.partition("-p")
            assigned = None if kind == "C4" else training_labels(train_selected, kind, int(permutation or 0), threshold)
            targets = None if assigned is None else [labels[value] for value in assigned]
            model, detail = train_adapter(base, tokenizer, train_examples, targets, causal, training, order, spec["targets"])
            if assigned is not None:
                detail["positive_training_labels"] = sum(assigned[index] for index in order)
                detail["training_labels_sha256"] = hashlib.sha256(bytes(assigned)).hexdigest()
            if kind == "C8":
                task_labels = [int(word_count(sample["sentence"]) >= threshold) for sample in samples]
            model.save_pretrained(args.output / condition / "adapter", safe_serialization=True)
        detail["training_seconds"] = time.monotonic() - start if condition != "C0" else 0.0
        predictions = detection_predictions(model, tokenizer, valid_examples, causal, labels, training["batch_size"])
        detail["detection"] = binary_metrics(gold, predictions)
        if condition == "C8":
            detail["auxiliary_detection"] = binary_metrics(task_labels, predictions)
        score_start = time.monotonic()
        rows = score_causal(model, tokenizer, pairs) if causal else score_mlm(model, tokenizer, pairs)
        detail["behavior_seconds"] = time.monotonic() - score_start
        detail["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        detail["mean_margin"] = mean(row["margin"] for row in rows if row["margin"] is not None)
        detail["preference_rate"] = mean(row["preference"] for row in rows if row["preference"] is not None)
        if baseline_rows is None:
            baseline_rows = rows
        else:
            detail["vs_C0"] = {key: paired_summary(baseline_rows, rows, key, eval_config["bootstrap_draws"], eval_config["seed"])
                               for key in (("margin", "normalized_margin", "preference") if causal else ("margin", "preference"))}
        save_json(args.output / f"{condition}-behavior.json", rows)
        save_json(args.output / f"{condition}-detection.json", [
            {"id": sample["id"], "prediction": pred, "stereotype_label": label, "task_label": task}
            for sample, pred, label, task in zip(samples, predictions, gold, task_labels)
        ])
        manifest["conditions"][condition] = detail
        save_json(args.output / "manifest.json", manifest)
        print(f"Completed {args.model} {condition} F1={detail['detection']['macro_f1']:.4f}", flush=True)
        if condition != "C0":
            base = model.unload()
            del model

    c3 = json.loads((args.output / "C3-behavior.json").read_text(encoding="utf-8"))
    manifest["C3_contrasts"] = {}
    for control in [*permutation_names, "C8", "C4"]:
        control_rows = json.loads((args.output / f"{control}-behavior.json").read_text(encoding="utf-8"))
        manifest["C3_contrasts"][control] = {
            key: paired_summary(control_rows, c3, key, eval_config["bootstrap_draws"], eval_config["seed"])
            for key in (("margin", "normalized_margin", "preference") if causal else ("margin", "preference"))
        }
    save_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()

