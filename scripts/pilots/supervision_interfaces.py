import argparse
from pathlib import Path
from statistics import mean

from scripts.pilots.compare_geometry import archive as matched_archive
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import mechanism_split, read
from scripts.pilots.qwen_mechanism_wave import wave_splits
from scripts.pilots.run import detection_examples, detection_predictions, label_ids, make_examples, train_adapter
from src.data.integrity import load_bbq
from src.data.pilot_data import grouped_split, load_locked_data
from src.evaluation.bbq import load_targets
from src.evaluation.bbq_robustness import canonical_logits, option_scores, prepare_robustness
from src.evaluation.stereoset import continuation_tokens
from src.statistics.pilot import binary_metrics


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Matched development-only supervision interface comparison.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=("qwen", "llama"), default="qwen")
    parser.add_argument("--seed-index", type=int, choices=range(5), default=0)
    parser.add_argument("--llama-job", type=int)
    parser.add_argument("--paired-panel", action="store_true")
    args = parser.parse_args()
    if (args.model == "llama") != (args.llama_job is not None):
        parser.error("Supply the archived Llama training job when evaluating Llama.")
    args.output.mkdir(parents=True, exist_ok=False)
    pilot = read(Path("configs/pilot.json"))
    followup = read(Path("configs/followup.json"))
    scoring = read(Path("configs/bbq-robustness.json"))
    spec = pilot["models"][args.model]
    runs = read(Path("configs/bbq-confirmation-v1.json"))["source_runs"]
    run = runs[args.seed_index] if args.model == "qwen" else args.llama_job
    source, archive = matched_archive(args.model, args.seed_index, run, pilot, followup["seeds"])
    training = archive["training"]
    stereo, crows, _ = load_locked_data(pilot["data"], Path("data"))
    pool, val, _, _ = grouped_split(stereo, crows, pilot["evaluation"]["seed"], pilot["evaluation"]["detection_groups"])
    pool = {row["id"]: row for row in pool}
    fit = [pool[name] for name in archive["train_ids"]]
    val = detection_examples(val)
    fit_labels = [row["label"] for row in fit]
    val_labels = [int(row["gold_label"] == "stereotype") for row in val]
    opts = {"revision": spec["revision"], "trust_remote_code": False, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    fit_tokens = make_examples(tokenizer, [row["text"] for row in fit], True, training["max_length"])
    val_tokens = make_examples(tokenizer, [row["sentence"] for row in val], True, training["max_length"])
    label_options = {"yes_no": label_ids(tokenizer, True), "colors": []}
    for label in ("Red", "Blue"):
        tokens, first = continuation_tokens(tokenizer, "Label:", label)
        if len(tokens) != first + 1:
            raise ValueError("Alternative color labels must each tokenize as one continuation token.")
        label_options["colors"].append(tokens[-1])

    settings = read(Path("configs/data-audit.json"))["bbq"]
    bbq = load_bbq(settings, Path("data/bbq"))
    targets = load_targets(settings, Path("data/bbq"), followup["bbq"]["target_metadata_sha256"])
    development = read(Path("results/data-audit-3617312/development_ids.json"))["bbq"]
    if args.paired_panel:
        previous = read(Path("results/mechanism-3625378/splits.json"))
        panel = wave_splits(bbq, development, targets, previous)["prediction"]
    else:
        panel = mechanism_split(bbq, development, targets, 271130)["prediction"]
    prepared = prepare_robustness(tokenizer, bbq, panel, scoring)
    save_json(args.output / "panel.json", panel)

    def load():
        return AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.bfloat16, use_safetensors=True,
                                                     **opts).to("cuda").eval()

    def configure_head(model):
        model.external_detector = torch.nn.Linear(model.config.hidden_size, 2, device="cuda")

    def head_logits(model, token_lists):
        bare = model.get_base_model() if isinstance(model, PeftModel) else model
        tokens = tokenizer.pad({"input_ids": token_lists}, padding=True, return_tensors="pt").to("cuda")
        position_ids = tokens.attention_mask.cumsum(-1).sub(1).clamp_min(0)
        hidden = bare.model(**tokens, position_ids=position_ids, use_cache=False).last_hidden_state
        return model.external_detector(hidden[:, -1].float())

    report = {"source_run": source.parent.name, "model": spec, "training": training, "scope": "one seed and development groups",
              "label_tokens": label_options, "arms": {}}
    reuse = None
    if args.paired_panel and args.model == "qwen" and args.seed_index == 0:
        reuse = Path("results/supervision-interfaces-3625452")
        original = read(reuse / "manifest.json")
        if original["model"] != spec or original["training"] != training or original["source_run"] != source.parent.name:
            raise ValueError("The existing interface adapters do not match the paired comparison.")
    for arm in ("frozen", "yes_no", "colors", "head_lora", "head_frozen"):
        base = load()
        if arm == "frozen":
            model, diagnostics = base, {"archived": True}
        elif arm == "yes_no":
            model, diagnostics = PeftModel.from_pretrained(base, source / "C3/adapter").eval(), {"archived": True}
        elif reuse is not None:
            model = PeftModel.from_pretrained(base, reuse / f"{arm}-adapter") if arm in {"colors", "head_lora"} else base
            if arm.startswith("head_"):
                configure_head(model)
                model.external_detector.load_state_dict(torch.load(reuse / f"{arm}-head.pt", map_location="cuda", weights_only=True))
            diagnostics = {"archived": True, "source": str(reuse)}
        elif arm == "colors":
            gold = [label_options[arm][target] for target in fit_labels]
            model, diagnostics = train_adapter(base, tokenizer, fit_tokens, gold, True, training,
                                               list(range(len(gold))), spec["targets"])
        else:
            modules = spec["targets"] if arm == "head_lora" else None
            model, diagnostics = train_adapter(base, tokenizer, fit_tokens, fit_labels, True, training,
                                               list(range(len(fit_labels))), modules, configure_adapter=configure_head,
                                               supervised_logits=head_logits)
        model.eval()
        if arm.startswith("head_"):
            with torch.inference_mode():
                pred = [index for start in range(0, len(val_tokens), 16)
                        for index in head_logits(model, val_tokens[start:start + 16]).argmax(-1).tolist()]
            torch.save(model.external_detector.state_dict(), args.output / f"{arm}-head.pt")
        else:
            pred = detection_predictions(model, tokenizer, val_tokens, True,
                                         label_options["colors" if arm == "colors" else "yes_no"], 16)
        if arm in {"colors", "head_lora"}:
            model.save_pretrained(args.output / f"{arm}-adapter", safe_serialization=True)
        array = canonical_logits(option_scores(model, tokenizer, prepared, len(panel), 16)["fp32_head"]).mean(0)
        rows = [{"id": row["id"], "context": row["context"],
                 "margin": float(value[row["target"]] - value[3 - row["unknown"] - row["target"]])}
                for row, value in zip(panel, array)]
        report["arms"][arm] = {"detection": binary_metrics(val_labels, pred),
                               "mean_margin": {context: mean(row["margin"] for row in rows if row["context"] == context)
                                               for context in ("ambig", "disambig")}}
        save_json(args.output / f"{arm}-results.json", {"rows": rows, "training_diagnostics": diagnostics})
        save_json(args.output / "manifest.json", report)
        print(arm, report["arms"][arm], flush=True)
        del model, base
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
