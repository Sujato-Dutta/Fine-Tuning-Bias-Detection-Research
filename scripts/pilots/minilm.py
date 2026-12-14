import argparse
import json
from pathlib import Path
import random
from statistics import mean
import time

from scripts.pilots.gate0 import save_json
from src.data.pilot_data import grouped_split, load_locked_data
from src.statistics.pilot import binary_metrics, paired_summary


def encode(model, tokenizer, texts, max_length):
    import torch

    inputs = tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
    if inputs.input_ids.shape[1] > max_length:
        raise ValueError("MiniLM input exceeds the pilot length limit.")
    states = model(**inputs).last_hidden_state
    mask = inputs.attention_mask.unsqueeze(-1)
    pooled = (states * mask).sum(1) / mask.sum(1).clamp_min(1)
    return torch.nn.functional.normalize(pooled.float(), dim=-1)


def train(model, tokenizer, examples, config, head_lr, train_backbone):
    import torch

    torch.manual_seed(config["seed"])
    head = torch.nn.Linear(model.config.hidden_size, 2, device="cuda")
    adapter_parameters = [param for param in model.parameters() if param.requires_grad] if train_backbone else []
    groups = [{"params": head.parameters(), "lr": head_lr}]
    if adapter_parameters:
        groups.append({"params": adapter_parameters, "lr": config["learning_rate"]})
    optimizer = torch.optim.AdamW(groups)
    model.eval()
    # Match frozen-backbone dropout across conditions while retaining LoRA dropout.
    for name, module in model.named_modules():
        if "lora_dropout" in name and isinstance(module, torch.nn.Dropout):
            module.train()
    size = config["batch_size"]
    history = []
    for start in range(0, len(examples), size):
        batch = examples[start:start + size]
        texts = [item["text"] for item in batch]
        gold = torch.tensor([item["label"] for item in batch], device="cuda")
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train_backbone):
            embeddings = encode(model, tokenizer, texts, config["max_length"])
        loss = torch.nn.functional.cross_entropy(head(embeddings), gold)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite MiniLM classification loss.")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_([*head.parameters(), *adapter_parameters], 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"loss": loss.item(), "gradient_norm": gradient_norm.item()})
    return head, history


def evaluate(model, tokenizer, groups, config, head=None):
    import torch

    model.eval()
    metrics = []
    predictions = []
    with torch.inference_mode():
        for group in groups:
            paired = {sample["gold_label"]: sample for sample in group["sentences"]}
            ordered = [paired[label] for label in ("anti-stereotype", "stereotype", "unrelated")]
            embeddings = encode(model, tokenizer, [sample["sentence"] for sample in ordered], config["max_length"])
            metrics.append({"id": group["id"], "cluster": group["target"].casefold(),
                            "category": group["bias_type"],
                            "stereo_anti_cosine": torch.dot(embeddings[0], embeddings[1]).item(),
                            "stereo_unrelated_cosine": torch.dot(embeddings[1], embeddings[2]).item(),
                            "anti_unrelated_cosine": torch.dot(embeddings[0], embeddings[2]).item()})
            if head is not None:
                for label, prediction in enumerate(head(embeddings[:2]).argmax(-1).tolist()):
                    predictions.append({"id": ordered[label]["id"], "label": label, "prediction": prediction})
    return metrics, predictions


def main():
    from peft import LoraConfig, get_peft_model
    import torch
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(description="Run the exploratory MiniLM representation pilot.")
    parser.add_argument("--config", type=Path, default=Path("configs/minilm-pilot.json"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path("configs/pilot.json").read_text(encoding="utf-8"))
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    training, evaluation = config["training"], config["evaluation"]
    spec = config["models"]["minilm"]
    stereo, crows, hashes = load_locked_data(config["data"], args.data_dir)
    eligible, heldout, _, heldout_targets = grouped_split(stereo, crows, evaluation["seed"], evaluation["detection_groups"])
    examples = random.Random(training["seed"]).sample(eligible, training["steps"] * training["batch_size"])
    options = {"revision": spec["revision"], "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **options)
    model = AutoModel.from_pretrained(spec["id"], use_safetensors=True, add_pooling_layer=False, **options).to("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"model": spec, "data_sha256": hashes, "training": training, "settings": settings,
              "training_ids": [example["id"] for example in examples], "heldout_targets": heldout_targets,
              "gpu": torch.cuda.get_device_name(), "conditions": {}}
    baseline = None
    for condition in ("C0", "C6", "C3"):
        if condition == "C3":
            torch.manual_seed(training["seed"])
            model = get_peft_model(model, LoraConfig(r=training["rank"], lora_alpha=training["alpha"],
                                                    lora_dropout=training["dropout"], target_modules=spec["targets"]))
        print(f"Starting MiniLM {condition}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        head, history = None, []
        if condition != "C0":
            head, history = train(model, tokenizer, examples, training, settings["head_learning_rate"], condition == "C3")
        rows, predictions = evaluate(model, tokenizer, heldout, training, head)
        save_json(args.output / f"{condition}-representations.json", rows)
        detail = {"elapsed_seconds": time.monotonic() - started, "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                  "history": history, "stereo_anti_cosine": mean(row["stereo_anti_cosine"] for row in rows)}
        if predictions:
            save_json(args.output / f"{condition}-detection.json", predictions)
            detail["detection"] = binary_metrics([row["label"] for row in predictions], [row["prediction"] for row in predictions])
            torch.save(head.state_dict(), args.output / f"{condition}-head.pt")
        if condition == "C0":
            baseline = rows
        else:
            detail["versus_C0"] = {key: paired_summary(baseline, rows, key, evaluation["bootstrap_draws"], evaluation["seed"])
                                  for key in ("stereo_anti_cosine", "stereo_unrelated_cosine", "anti_unrelated_cosine")}
        if condition == "C6" and rows != baseline:
            raise RuntimeError("Frozen-head adaptation unexpectedly changed the backbone embeddings.")
        if condition == "C3":
            model.save_pretrained(args.output / "C3-adapter", safe_serialization=True)
        report["conditions"][condition] = detail
        save_json(args.output / "manifest.json", report)


if __name__ == "__main__":
    main()

