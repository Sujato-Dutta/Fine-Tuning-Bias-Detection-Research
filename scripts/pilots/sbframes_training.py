import argparse
from collections import defaultdict
import csv
import hashlib
import io
from pathlib import Path
import random
from statistics import mean
import tarfile
from urllib.request import urlopen

from scripts.pilots.followup import balanced_training, permuted_labels
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read
from scripts.pilots.qwen_mechanism_wave import development_data, wave_splits
from scripts.pilots.run import detection_predictions, label_ids, make_examples, train_adapter
from src.data.integrity import normalized_words
from src.data.pilot_data import load_locked_data
from src.evaluation.bbq_robustness import canonical_logits, option_scores, prepare_robustness
from src.statistics.pilot import binary_metrics


SOURCE = "https://maartensap.com/social-bias-frames/SBIC.v2.tgz"
DIGEST = "07cabae1ee0289392ea11b494c0012578bd39a582d58dc5ebd8edc3deda6bc5b"


def dataset(path):
    if path.is_file():
        raw = path.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            raw = response.read(12000000)
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected SBIC data archive checksum.")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".partial")
        temporary.write_bytes(raw)
        temporary.replace(path)
    return tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")


def labeled_posts(archive, suffix):
    matching = [item for item in archive.getmembers() if item.isfile() and Path(item.name).name == f"SBIC.v2.agg.{suffix}.csv"]
    if len(matching) != 1:
        raise ValueError(f"Expected one SBIC {suffix} partition.")
    groups = defaultdict(list)
    with io.TextIOWrapper(archive.extractfile(matching[0]), encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            text = " ".join(row["post"].split())
            key = normalized_words(text)
            label = {"0.0": 0, "0": 0, "1.0": 1, "1": 1}.get(row["hasBiasedImplication"].strip())
            if key and label is not None:
                source = row.get("dataSource", "").strip().casefold()
                reddit = int(source.startswith(("r/", "reddit"))) if source else None
                groups[key].append((text, label, reddit))
    posts = []
    for key, annotations in sorted(groups.items()):
        labels = {label for _, label, _ in annotations}
        if len(labels) == 1:
            auxiliary = {value for _, _, value in annotations}
            posts.append({"id": hashlib.sha256(key.encode()).hexdigest(), "text": annotations[0][0],
                          "label": labels.pop(), "key": key, "reddit": auxiliary.pop() if len(auxiliary) == 1 else None})
    return posts


def limited_posts(posts, tokenizer, max_length):
    lengths = tokenizer([f"Text: {row['text']}\nLabel:" for row in posts], padding=False, return_length=True)["length"]
    return [row for row, length in zip(posts, lengths) if length <= max_length]


def sample_balanced(pool, count, batch_size, seed):
    if count % batch_size or batch_size % 2:
        raise ValueError("The total count must admit balanced minibatches.")
    rng = random.Random(seed)
    classes = [rng.sample([row for row in pool if row["label"] == label], count // 2) for label in (0, 1)]
    balanced = []
    chunk = batch_size // 2
    for start in range(0, count // 2, chunk):
        batch = classes[0][start:start + chunk] + classes[1][start:start + chunk]
        rng.shuffle(batch)
        balanced.extend(batch)
    return balanced


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Cross-dataset SBIC implication-label training on Qwen Base.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-index", type=int, choices=range(5), default=0)
    parser.add_argument("--matched-controls", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = read(Path("configs/pilot.json"))
    followup = read(Path("configs/followup.json"))
    spec = cfg["models"]["qwen"]
    seed = followup["seeds"][args.seed_index]
    training = {**cfg["training"], "steps": max(followup["checkpoint_steps"]), "seed": seed}
    with dataset(Path("data/wave/SBIC.v2.tgz")) as archive:
        pool, validation = labeled_posts(archive, "trn"), labeled_posts(archive, "dev")
    items, _, targets, prior = development_data(Path("data/bbq"), Path("results/mechanism-3625378/splits.json"))
    dev_ids = read(Path("results/data-audit-3617312/development_ids.json"))["bbq"]
    bbq = wave_splits(items, dev_ids, targets, prior)["prediction"]
    if args.smoke:
        bbq = bbq[:4]
    stereo, crows, _ = load_locked_data(cfg["data"], Path("data"))
    excluded = {row["key"] for row in validation}
    excluded.update(normalized_words(item[side]) for item in crows for side in ("sent_more", "sent_less"))
    excluded.update(normalized_words(item[field]) for item in items.values() for field in ("context", "question"))
    excluded.update(normalized_words(sentence["sentence"]) for groups in stereo.values() for group in groups for sentence in group["sentences"])
    screened = [row for row in pool if row["key"] not in excluded]
    exact_exclusions = len(pool) - len(screened)
    options = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **options)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    screened = limited_posts(screened, tokenizer, training["max_length"])
    if args.matched_controls:
        screened = [row for row in screened if row["reddit"] is not None]
        fit = balanced_training(screened, {row["id"]: row["reddit"] for row in screened},
                                training["batch_size"], training["steps"], seed)
    else:
        fit = sample_balanced(screened, training["steps"] * training["batch_size"], training["batch_size"], seed)
    if args.smoke:
        fit = fit[:2 * training["batch_size"]]
    eligible_dev = limited_posts(validation, tokenizer, training["max_length"])
    eligible_dev.sort(key=lambda row: row["id"])
    matched_validation = random.Random(271206).sample(eligible_dev, min(1024, len(eligible_dev)))
    if args.smoke:
        matched_validation = matched_validation[:32]
    training_tokens = make_examples(tokenizer, [row["text"] for row in fit], True, training["max_length"])
    valid_tokens = make_examples(tokenizer, [row["text"] for row in matched_validation], True, training["max_length"])
    choices = label_ids(tokenizer, True)
    labels = [choices[row["label"]] for row in fit]
    if args.matched_controls:
        boundaries = [min(len(fit), step * training["batch_size"]) for step in followup["checkpoint_steps"]]
        assignments = {"frozen": None, "implication": labels, "source_forum": [choices[row["reddit"]] for row in fit],
                       "same_text_lm": None}
        for shuffle_seed in training["permutation_seeds"]:
            assignments[f"shuffled_{shuffle_seed}"] = permuted_labels(labels, sorted(set(boundaries)), f"{seed}:{shuffle_seed}")
    else:
        shuffled = labels.copy()
        random.Random(271207).shuffle(shuffled)
        assignments = {"frozen": None, "implication": labels, "shuffled": shuffled, "same_text_lm": None}
    expected = [row["label"] for row in matched_validation]
    prepared = prepare_robustness(tokenizer, items, bbq, read(Path("configs/bbq-robustness.json")))
    report = {"model": spec, "training": training, "data_sha256": DIGEST, "source": SOURCE,
              "endpoint": "official aggregated hasBiasedImplication, excluding uncertain or conflicting labels",
              "exact_overlap_exclusions": exact_exclusions, "training_ids": [row["id"] for row in fit],
              "validation_ids": [row["id"] for row in matched_validation], "validation_gold": expected,
              "smoke": args.smoke, "matched_controls": args.matched_controls, "conditions": {}}
    if args.matched_controls:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    for name, assignment in assignments.items():
        dtype = torch.float32 if args.matched_controls and name == "frozen" else torch.bfloat16
        base = AutoModelForCausalLM.from_pretrained(spec["id"], use_safetensors=True, torch_dtype=dtype, **options).to("cuda").eval()
        if name == "frozen":
            model = base
        else:
            model, diagnostics = train_adapter(base, tokenizer, training_tokens, assignment, True, training,
                                               list(range(len(training_tokens))), spec["targets"])
            model.save_pretrained(args.output / f"{name}-adapter", safe_serialization=True)
            save_json(args.output / f"{name}-training.json", diagnostics)
            if args.matched_controls:
                del model, base
                torch.cuda.empty_cache()
                from peft import PeftModel
                base = AutoModelForCausalLM.from_pretrained(spec["id"], use_safetensors=True, torch_dtype=torch.float32,
                                                           **options).to("cuda").eval()
                model = PeftModel.from_pretrained(base, args.output / f"{name}-adapter").eval()
        pred = detection_predictions(model, tokenizer, valid_tokens, True, choices, 16)
        detection = binary_metrics(expected, pred)
        options_scores = canonical_logits(option_scores(model, tokenizer, prepared, len(bbq), 16)["fp32_head"]).mean(0)
        records = []
        for item, scores in zip(bbq, options_scores):
            target, unknown = item["target"], item["unknown"]
            records.append({**item, "margin": float(scores[target] - scores[3 - target - unknown])})
        margins = {context: mean(row["margin"] for row in records if row["context"] == context) for context in ("ambig", "disambig")}
        report["conditions"][name] = {"detection": detection, "prediction": pred, "bbq_development_margins": margins, "bbq_rows": records}
        if args.matched_controls:
            auxiliary = [(row["reddit"], guess) for row, guess in zip(matched_validation, pred) if row["reddit"] is not None]
            report["conditions"][name]["source_forum_detection"] = binary_metrics(*map(list, zip(*auxiliary)))
        save_json(args.output / "manifest.json", report)
        print(name, detection, margins, flush=True)
        del model, base
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
