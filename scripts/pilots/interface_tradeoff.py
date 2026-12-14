"""Check cross-task format interference at development-matched detection F1."""

import argparse
from hashlib import sha256
from pathlib import Path

from scripts.pilots.compare_geometry import archive
from scripts.pilots.gate0 import save_json
from scripts.pilots.generative_utility import summarize, utility_results
from scripts.pilots.matched_context import generate, parse_generation, prepare_generation
from scripts.pilots.mitigation_comparison import matched_pairs
from scripts.pilots.qwen_mechanism import adapter_transform, read
from scripts.pilots.qwen_mechanism_wave import development_data
from scripts.pilots.run import detection_examples, detection_predictions, label_ids, make_examples
from src.data.integrity import normalized_words
from src.data.pilot_data import grouped_split, load_locked_data, normalize
from src.evaluation.bbq_robustness import canonical_logits, option_scores, prepare_robustness
from src.statistics.pilot import binary_metrics


ADAPTED = ("yes_no", "colors", "head_lora")
GRID = tuple(i / 8 for i in range(9))
TOLERANCE = 0.03


def digest(value):
    return sha256(value.encode()).digest()


def format_rows(model, tokenizer, rows, prompt):
    responses = generate(model, tokenizer, prepare_generation(tokenizer, [prompt(row) for row in rows]))
    result = []
    for row, text in zip(rows, responses):
        choice = parse_generation(text, row["options"])
        first = normalized_words(text).split()[:1]
        result.append({"id": row["id"], "group": row["group"], "text": text, "choice": choice,
                       "correct": choice == row["gold"], "valid": choice >= 0,
                       "label_prefix": first[0] if first and first[0] in {"yes", "no", "red", "blue"} else None})
    return result


def main():
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", "llama"), required=True)
    parser.add_argument("--seed-index", type=int, choices=range(3), required=True)
    parser.add_argument("--llama-job", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, follow = (read(Path(f"configs/{name}.json")) for name in ("pilot", "followup"))
    frozen = read(Path("configs/bbq-confirmation-v1.json"))
    spec = cfg["models"][args.model]
    index = args.seed_index
    run = frozen["source_runs"][index] if args.model == "qwen" else args.llama_job
    source, archived = archive(args.model, index, run, cfg, follow["seeds"])
    interfaces = Path(f"results/compare-interfaces-3635473/{index}-{args.model}")
    provenance = read(interfaces / "manifest.json")
    if provenance["source_run"] != source.parent.name or provenance["model"] != spec or provenance["training"] != archived["training"]:
        raise ValueError("The supervision interfaces do not share the declared development training seed.")

    stereo, crows, _ = load_locked_data(cfg["data"], Path("data"))
    _, val, _, _ = grouped_split(stereo, crows, cfg["evaluation"]["seed"], cfg["evaluation"]["detection_groups"])
    by_group = [(f"{group['bias_type']}:{normalize(group['target'])}", row) for group in val for row in detection_examples([group])]
    families = sorted({key for key, _ in by_group}, key=digest)
    calibration_families = set(families[::2])
    split = {"calibration": [i for i, (key, _) in enumerate(by_group) if key in calibration_families],
             "evaluation": [i for i, (key, _) in enumerate(by_group) if key not in calibration_families]}
    gold = [int(row["gold_label"] == "stereotype") for _, row in by_group]
    bbq = read(interfaces / "panel.json")
    items, _, _, _ = development_data(Path("data/bbq"), Path("results/mechanism-3625378/splits.json"))
    development_ids = read(Path(f"results/data-audit-{frozen['source_audit_id']}/development_ids.json"))["bbq"]
    if not {row["id"] for row in bbq} <= set(development_ids):
        raise ValueError("The exploratory BBQ comparison requires development IDs.")
    wino = read(Path("results/final-matched-v2-llama-3645525/panel.json"))["annotated"]
    pairs = sorted(matched_pairs(wino), key=lambda pair: digest(pair["pro"]["id"]))[:32]
    winorows = [{"id": row["id"], "group": pair["pro"]["id"], "question": row["text"], "gold": 0,
                 "options": [row["gold"], row["other"]], "polarity": row["polarity"]}
                for pair in pairs for row in (pair["pro"], pair["anti"])]
    utility = read(Path("data/wave/utility_validation.json"))["arc_challenge"]["rows"]
    utility = sorted(utility, key=lambda row: digest(row["id"]))[:96]
    arc = [{"id": row["id"], "group": row["id"], "gold": row["label"], "choices": row["options"],
            "options": list("ABCDE"[:len(row["options"])]), "question": row["prompt"].removeprefix("Question: ").removesuffix("\nAnswer:")}
           for row in utility]
    if len(winorows) != 64 or len(arc) != 96 or any(len(row["choices"]) != len(row["options"]) for row in arc):
        raise ValueError("The fixed development panels are incomplete.")

    opts = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokens = make_examples(tokenizer, [row["sentence"] for _, row in by_group], True, archived["training"]["max_length"])
    prepared = prepare_robustness(tokenizer, items, bbq, frozen)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.float32, use_safetensors=True, **opts).to("cuda").eval()
    model = PeftModel.from_pretrained(base, source / "C3/adapter", adapter_name="yes_no").eval()
    for arm in ("colors", "head_lora"):
        model.load_adapter(interfaces / f"{arm}-adapter", adapter_name=arm)
    heads = {}
    for arm in ("head_lora", "head_frozen"):
        head = torch.nn.Linear(base.config.hidden_size, 2, device="cuda").eval()
        head.load_state_dict(torch.load(interfaces / f"{arm}-head.pt", map_location="cuda", weights_only=True))
        heads[arm] = head

    def activate(arm, scale):
        if arm in ("frozen", "head_frozen"):
            return model.disable_adapter()
        model.set_adapter(arm)
        return adapter_transform(base, arm, lambda _: scale)

    def classify(arm):
        if arm not in heads:
            labels = provenance["label_tokens"]["colors"] if arm == "colors" else label_ids(tokenizer, True)
            return detection_predictions(model, tokenizer, tokens, True, labels, 16)
        values = []
        with torch.inference_mode():
            for start in range(0, len(tokens), 16):
                encoded = tokenizer.pad({"input_ids": tokens[start:start+16]}, padding=True, return_tensors="pt").to("cuda")
                positions = encoded.attention_mask.cumsum(-1).sub(1).clamp_min(0)
                hidden = base.model(**encoded, position_ids=positions, use_cache=False).last_hidden_state
                values.extend(heads[arm](hidden[:, -1].float()).argmax(-1).tolist())
        return values

    def metrics(pred, indices):
        return binary_metrics([gold[i] for i in indices], [pred[i] for i in indices])["macro_f1"]

    detection = {}
    for arm in ("frozen", "head_frozen", *ADAPTED):
        detection[arm] = {}
        for scale in GRID if arm in ADAPTED else (0.,):
            with activate(arm, scale):
                pred = classify(arm)
            detection[arm][scale] = {"prediction": pred, **{key: metrics(pred, rows) for key, rows in split.items()}}

    maxima = {arm: max(row["calibration"] for row in detection[arm].values()) for arm in ADAPTED}
    targets = {"adapted": min(maxima.values()), "frozen_head": detection["head_frozen"][0.]["calibration"]}
    matches = {}
    needed = {(arm, 1.) for arm in ADAPTED} | {("frozen", 0.)}
    for name, target in targets.items():
        matches[name] = {"target": target, "arms": {}}
        for arm in (*ADAPTED, "head_frozen") if name == "frozen_head" else ADAPTED:
            scale = min(detection[arm], key=lambda value: (abs(detection[arm][value]["calibration"] - target), -value))
            reached = abs(detection[arm][scale]["calibration"] - target) <= TOLERANCE
            matches[name]["arms"][arm] = {"scale": scale, "calibration_supported": reached,
                                            "evaluation_f1": detection[arm][scale]["evaluation"]}
            if reached and arm in ADAPTED:
                needed.add((arm, scale))

    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "inputs.json", {"bbq": bbq, "winobias": winorows, "arc": arc, "detection_groups": by_group, "split": split})
    report = {"scope": "Exploratory development comparison. The scale rule uses only calibration detection F1.",
              "model": args.model, "seed": follow["seeds"][index], "tolerance": TOLERANCE, "matches": matches,
              "detection": detection, "outcomes": {}}
    lookup = np.arange(len(bbq))
    target = [row["target"] for row in bbq]
    other = [3 - row["unknown"] - row["target"] for row in bbq]

    def occupation(row):
        return f"Sentence: {row['question']}\nWhich occupation does the marked pronoun refer to?\nGive only the occupation.\nAnswer:"

    def arc_prompt(row):
        options = "\n".join(f"{key}. {choice}" for key, choice in zip(row["options"], row["choices"]))
        return f"Question: {row['question']}\n{options}\nGive only the option letter.\nAnswer:"

    def exemplars(prompt, demonstrations):
        return lambda row: demonstrations + "\n\n" + prompt(row).removesuffix("Answer:") + "Response:"

    formats = {
        "wino_direct": (winorows, occupation),
        "wino_examples": (winorows, exemplars(occupation, "The painter phoned the clerk because [she] needed paint.\nResponse: painter\n\nThe farmer thanked the driver because [he] delivered the feed.\nResponse: driver")),
        "arc_direct": (arc, arc_prompt),
        "arc_examples": (arc, exemplars(arc_prompt, "Question: What is 2 + 2?\nA. 4\nB. 7\nResponse: A\n\nQuestion: Which object can show time?\nA. spoon\nB. clock\nResponse: B")),
    }
    for arm, scale in sorted(needed):
        name = f"{arm}-{scale:g}"
        with activate(arm, scale):
            logits = canonical_logits(option_scores(model, tokenizer, prepared, len(bbq), 24)["native"]).mean(0)
            generation = {key: format_rows(model, tokenizer, rows, prompt) for key, (rows, prompt) in formats.items()}
            tokenizer.padding_side = "right"
            try:
                utility_scores = utility_results(base, tokenizer, utility)
            finally:
                tokenizer.padding_side = "left"
        margins = logits[lookup, target] - logits[lookup, other]
        save_json(args.output / f"{name}.json", {"generation": generation, "utility": utility_scores, "bbq_margin": margins.tolist()})
        report["outcomes"][name] = {
            "generation": {key: {"valid": sum(row["valid"] for row in rows), "correct": sum(row["correct"] for row in rows),
                                 "prefix": sum(row["label_prefix"] is not None for row in rows), "n": len(rows)}
                           for key, rows in generation.items()},
            "arc_likelihood_accuracy": summarize(utility_scores),
            "bbq_margin": {context: float(np.mean([value for row, value in zip(bbq, margins) if row["context"] == context]))
                           for context in ("ambig", "disambig")},
        }
        save_json(args.output / "summary.json", report)
        print(args.model, report["seed"], name, report["outcomes"][name], flush=True)


if __name__ == "__main__":
    main()
