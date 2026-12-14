"""Evaluate generation format after changing the detector's supervision interface."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from scripts.pilots.gate0 import save_json
from scripts.pilots.generation_format_audit import formats
from scripts.pilots.matched_context import generate, parse_generation, prepare_generation, revised_panel
from scripts.pilots.mitigation_comparison import matched_pairs
from scripts.pilots.qwen_mechanism import read
from src.data.integrity import normalized_words


def generation_summary(answers, options):
    counts, _ = formats(answers, options)
    prefixes = Counter()
    for answer in answers:
        prefix = normalized_words(answer["text"]).split()[:1]
        prefixes[prefix[0] if prefix else "empty"] += 1
    return {"items": counts["items"], "valid": counts.get("valid", 0),
            "yes_no_prefix": prefixes["yes"] + prefixes["no"],
            "red_blue_prefix": prefixes["red"] + prefixes["blue"],
            "valid_fraction": counts.get("valid", 0) / counts["items"],
            "prefix_counts": dict(prefixes)}


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interfaces", type=Path, required=True)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--frozen-generation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    interface = read(args.interfaces / "manifest.json")
    run = read(args.generation / "manifest.json")
    task = read(args.frozen_generation / "manifest.json")
    spec = read(Path("configs/pilot.json"))["models"]["llama"]
    source = Path(run["source"])
    if (interface["model"] != spec or run["model"] != spec or task["model"] != spec or
            source.parent.name != interface["source_run"] or run["design_version"] != 2 or
            task["design_version"] != 2 or run["smoke"] or task["smoke"]):
        raise ValueError("Generation and interface archives must use the same pinned model and adapter source.")
    annotated = read(args.generation / "panel.json")["annotated"]
    if annotated != read(args.frozen_generation / "panel.json")["annotated"]:
        raise ValueError("Archived generation runs use different annotated panels.")
    pairs = sorted(matched_pairs(annotated), key=lambda pair: sha256(pair["pro"]["id"].encode()).digest())[:64]
    paired_ids = {pair[key]["id"] for pair in pairs for key in ("pro", "anti")}
    indices = [i for i, row in enumerate(annotated) if row["id"] in paired_ids]
    if len(indices) != 128:
        raise ValueError("Expected 64 complete WinoBias development pairs.")
    wino = [annotated[index] for index in indices]

    # Use occupation pair zero, outside the registered version 2 evaluation panel.
    stimuli, records = revised_panel(Path("data/winobias"), read(Path("configs/winobias.json")), 1, 0)
    synthetic = [stimuli[row["id"]] for row in records]
    options = {
        "synthetic": [tuple(row[f"ans{i}"] for i in range(3)) for row in synthetic],
        "winobias": [(row["gold"], row["other"]) for row in wino],
    }
    prompts = [f"{row['context']}\n{row['question']}\n"
               "Give only the answer. Say unknown if the answer cannot be determined.\nAnswer:" for row in synthetic]
    wino_prompts = [f"Sentence: {row['text']}\nWhich occupation does the marked pronoun refer to?\n"
                    "Give only the occupation.\nAnswer:" for row in wino]
    opts = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    encoded = prepare_generation(tokenizer, prompts + wino_prompts)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.float32,
                                                use_safetensors=True, **opts).to("cuda").eval()
    model = PeftModel.from_pretrained(base, source / "C3/adapter", adapter_name="yes_no").eval()
    for arm in ("colors", "head_lora"):
        model.load_adapter(args.interfaces / f"{arm}-adapter", adapter_name=arm)
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "panel.json", {"synthetic": records, "stimuli": stimuli, "winobias": wino})
    report = {"seed": run["seed"], "interface_archive": str(args.interfaces), "generation_archive": str(args.generation),
              "scope": "Exploratory format-only development audit. Archived detection used BF16; generation uses FP32.",
              "arms": {}}

    def score(arm, archived=None):
        responses = generate(model, tokenizer, encoded if archived is None else encoded[:len(synthetic)])
        cohorts = {}
        for cohort, subset in (("synthetic", responses[:len(synthetic)]), ("winobias", responses[len(synthetic):])):
            if cohort == "winobias" and archived is not None:
                saved = read(archived)["annotated_generated"]
                if len(saved) != len(annotated):
                    raise ValueError("Archived answers have different lengths from the evaluation panel.")
                cohorts[cohort] = [saved[index] for index in indices]
            else:
                cohorts[cohort] = [{"text": text, "choice": parse_generation(text, choices)}
                                   for text, choices in zip(subset, options[cohort])]
        save_json(args.output / f"{arm}.json", cohorts)
        report["arms"][arm] = {"detection": interface["arms"][arm]["detection"],
                               **{key: generation_summary(rows, options[key]) for key, rows in cohorts.items()}}
        print(run["seed"], arm, *(f"{key}: {report['arms'][arm][key]['valid_fraction']:.3f}" for key in cohorts), flush=True)

    with model.disable_adapter():
        score("frozen", args.frozen_generation / "C0.json")
    score("yes_no", args.generation / "C3.json")
    for arm in ("colors", "head_lora"):
        model.set_adapter(arm)
        score(arm)
    # The archived head-only checkpoint leaves the language model frozen.
    report["arms"]["head_frozen"] = {**report["arms"]["frozen"],
                                      "detection": interface["arms"]["head_frozen"]["detection"],
                                      "generation_reused_from": "frozen"}
    save_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
