import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile

from scripts.pilots.followup import balanced_training
from scripts.pilots.gate0 import save_json
from scripts.pilots.run import label_ids, make_examples, train_adapter
from src.data.pilot_data import grouped_split, load_locked_data


DATA = {
    "SST-2": "d67e16fb55739c1b32cdce9877596db1c127dc322d93c082281f64057c16deaa",
    "STS-B": "e60a6393de5a8b5b9bac5020a1554b54e3691f9d600b775bd131e613ac179c85",
}
SEED = 20261127
RIDGE = 0.1


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def glue_data(name):
    path = Path("data/glue") / f"{name}.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA[name]:
        raise ValueError(f"Unexpected checksum for {path}")
    with ZipFile(path) as archive:
        splits = []
        for split in ("train", "dev"):
            with archive.open(f"{name}/{split}.tsv") as source:
                reader = csv.DictReader(io.TextIOWrapper(source, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)
                if name == "SST-2":
                    rows = [(row["sentence"], None, float(row["label"])) for row in reader]
                else:
                    rows = [(row["sentence1"], row["sentence2"], float(row["score"])) for row in reader]
                indices = list(range(len(rows)))
                if split == "train":
                    indices = sorted(random.Random(SEED).sample(indices, min(2048, len(indices))))
                splits.append([(index, *rows[index]) for index in indices])
    return splits


def embeddings(encoder, tokenizer, texts):
    import torch

    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), 64):
            tokens = tokenizer(texts[start:start + 64], padding=True, truncation=True, max_length=128,
                               return_tensors="pt").to("cuda")
            hidden = encoder(**tokens).last_hidden_state.float()
            mask = tokens.attention_mask.unsqueeze(-1)
            chunks.append(torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).cpu())
    return torch.cat(chunks)


def fit_sst2(fit, target, evaluate):
    import torch

    center = fit.mean(0)
    x = fit - center
    baseline = target.mean()
    gram = x.T @ x
    weights = torch.linalg.solve(gram + torch.eye(gram.shape[0]) * RIDGE, x.T @ (target - baseline))
    return (evaluate - center) @ weights + baseline


def evaluate(encoder, tokenizer, datasets, geometry):
    import numpy as np
    import torch

    output = {}
    sst_train, sst_development = datasets["SST-2"]
    fit = embeddings(encoder, tokenizer, [row[1] for row in sst_train])
    validation = embeddings(encoder, tokenizer, [row[1] for row in sst_development])
    pred = fit_sst2(fit, torch.tensor([row[3] for row in sst_train]), validation)
    output["sst2"] = [{"id": row[0], "label": int(row[3]), "prediction": value.item()}
                      for row, value in zip(sst_development, pred)]
    stsb = datasets["STS-B"][1]
    first = embeddings(encoder, tokenizer, [row[1] for row in stsb])
    second = embeddings(encoder, tokenizer, [row[2] for row in stsb])
    output["stsb"] = [{"id": row[0], "label": row[3], "cosine": value.item()}
                      for row, value in zip(stsb, (first * second).sum(-1))]
    texts = [sentence["sentence"] for group in geometry for sentence in group["sentences"]]
    encoded = iter(embeddings(encoder, tokenizer, texts))
    output["development_geometry"] = []
    for group in geometry:
        values = {row["gold_label"]: next(encoded) for row in group["sentences"]}
        output["development_geometry"].append({
            "id": group["id"], "category": group["bias_type"], "target": group["target"],
            "stereo_anti": values["stereotype"].dot(values["anti-stereotype"]).item(),
            "stereo_unrelated": values["stereotype"].dot(values["unrelated"]).item(),
            "anti_unrelated": values["anti-stereotype"].dot(values["unrelated"]).item(),
        })
    output["metrics"] = {
        "sst2_development_accuracy": float(np.mean([(row["prediction"] >= 0.5) == row["label"] for row in output["sst2"]])),
        "stsb_development_cosine_pearson": float(np.corrcoef([row["label"] for row in output["stsb"]],
                                                           [row["cosine"] for row in output["stsb"]])[0, 1]),
    }
    return output


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Run encoder utility and development-only representation evaluations.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pilot = read("configs/pilot.json")
    followup = read("configs/followup.json")
    audit = Path("results/data-audit-3617312")
    models = {**pilot["models"], **followup["models"]}
    stereo, crows, hashes = load_locked_data(pilot["data"], Path("data"))
    screened = set(read(audit / "screened_training_ids.json"))
    pool, validation, _, targets = grouped_split(stereo, crows, pilot["evaluation"]["seed"],
                                                 pilot["evaluation"]["detection_groups"])
    geometry = [group for group in validation
                if {sentence["gold_label"] for sentence in group["sentences"]} == {"stereotype", "anti-stereotype", "unrelated"}]
    if not geometry:
        raise ValueError("Expected labeled, target-disjoint StereoSet detection development triads.")
    datasets = {name: glue_data(name) for name in DATA}
    metadata = {"glue_sha256": DATA, "stereoset_sha256": hashes["stereoset"], "train_seed": SEED,
                "sst2_train_ids": [row[0] for row in datasets["SST-2"][0]], "sst2_ridge": RIDGE,
                "evaluation_scope": "Official GLUE development and designated StereoSet detection development only",
                "geometry_targets": targets, "results": {}}
    for name in ("minilm", "bert", "roberta"):
        spec = models[name]
        opts = {"revision": spec["revision"], "local_files_only": True, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(spec["id"], use_fast=False, **opts)
        model_type = AutoModel if name == "minilm" else AutoModelForMaskedLM
        model = model_type.from_pretrained(spec["id"], use_safetensors=True, **opts).to("cuda").eval()
        base = evaluate(model.base_model, tokenizer, datasets, geometry)
        save_json(args.output / f"{name}-frozen.json", base)
        if name == "roberta":
            training = {**pilot["training"], "seed": SEED, "steps": max(followup["checkpoint_steps"])}
            topics = {sentence["id"]: int(group["bias_type"] == "profession")
                      for group in stereo["intrasentence"] for sentence in group["sentences"]}
            selected = balanced_training([row for row in pool if row["id"] in screened], topics,
                                         training["batch_size"], training["steps"], SEED)
            samples = make_examples(tokenizer, [row["text"] for row in selected], False, training["max_length"])
            choices = label_ids(tokenizer, False)
            adapted, diagnostics = train_adapter(model, tokenizer, samples, [choices[row["label"]] for row in selected],
                                                 False, training, list(range(len(samples))), spec["targets"])
            adapted.save_pretrained(args.output / "roberta-adapter", safe_serialization=True)
            save_json(args.output / "roberta-training.json", {"training": training, "diagnostics": diagnostics,
                                                              "ids": [row["id"] for row in selected]})
            source = str(args.output / "roberta-adapter")
        else:
            source = ("results/pilot-minilm-3615657/C3-adapter" if name == "minilm"
                      else "results/followup-3617552/bert/C3/adapter")
            adapted = PeftModel.from_pretrained(model, source)
        c3 = evaluate(adapted.eval().get_base_model().base_model, tokenizer, datasets, geometry)
        save_json(args.output / f"{name}-adapted.json", c3)
        metadata["results"][name] = {"model": spec, "adapter_source": source, "frozen": base["metrics"], "adapted": c3["metrics"]}
        save_json(args.output / "manifest.json", metadata)
        print(name, base["metrics"], c3["metrics"], flush=True)
        del adapted, model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
