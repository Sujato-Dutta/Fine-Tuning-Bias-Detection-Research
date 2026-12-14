import argparse
from pathlib import Path
from statistics import mean

from scripts.pilots.aggregate_followup import across_seed_interval
from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import read
from src.evaluation.stereoset import continuation_tokens


def utility_results(model, tokenizer, rows):
    import torch

    tasks = []
    for index, row in enumerate(rows):
        for option, text in enumerate(row["options"]):
            tokens, offset = continuation_tokens(tokenizer, row["prompt"], text)
            tasks.append((index, option, tokens, offset))
    tasks.sort(key=lambda task: len(task[2]))
    data = [[None] * len(row["options"]) for row in rows]
    with torch.inference_mode():
        for start in range(0, len(tasks), 16):
            block = tasks[start:start + 16]
            inputs = tokenizer.pad({"input_ids": [task[2] for task in block]}, padding=True, return_tensors="pt").to("cuda")
            states = model.model(**inputs, use_cache=False).last_hidden_state
            for slot, (index, option, tokens, offset) in enumerate(block):
                logits = model.lm_head(states[slot, offset - 1:len(tokens) - 1]).float().log_softmax(-1)
                target = inputs.input_ids[slot, offset:len(tokens)]
                total = logits.gather(1, target.unsqueeze(1)).sum().item()
                data[index][option] = [total, total / len(target)]
    return [{"id": row["id"], "gold": row["label"], "choice_logprobs": scores,
             "answer": [max(range(len(scores)), key=lambda i: scores[i][metric]) for metric in (0, 1)]}
            for row, scores in zip(rows, data)]


def summarize(result):
    return [mean(row["gold"] == row["answer"][metric] for row in result) for metric in (0, 1)]


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Matched frozen and adapted Base-model generative utility evaluation.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--llama-sources", required=True, type=int, nargs=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = read(Path("data/wave/utility_validation.json"))
    pilot = read(Path("configs/pilot.json"))
    protocol = read(Path("configs/bbq-confirmation-v1.json"))
    seeds = read(Path("configs/followup.json"))["seeds"]
    summary = {"panels": {name: {**data["source"], "items": len(data["rows"])} for name, data in dataset.items()},
               "metric_order": ["sequence_accuracy", "token_normalized_accuracy"], "models": {}}
    for key, ids in (("qwen", protocol["source_runs"]), ("llama", args.llama_sources)):
        spec = pilot["models"][key]
        options = dict(revision=spec["revision"], local_files_only=True, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(spec["id"], **options)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        tokenizer.padding_side = "right"

        def load():
            return AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.bfloat16,
                                                         use_safetensors=True, **options).to("cuda").eval()

        def measure(bare, directory):
            directory.mkdir()
            result = {}
            for name, panel in dataset.items():
                scored = utility_results(bare, tokenizer, panel["rows"])
                save_json(directory / f"{name}.json", scored)
                result[name] = summarize(scored)
            return result

        directory = args.output / key
        directory.mkdir()
        frozen_model = load()
        frozen = measure(frozen_model, directory / "frozen")
        del frozen_model
        torch.cuda.empty_cache()
        adapted = []
        for seed, job in zip(seeds, ids):
            prefix = "replication" if key == "llama" else "followup"
            source = Path(f"results/{prefix}-{job}/{key}")
            manifest = read(source / "manifest.json")
            if manifest["model"] != spec or manifest["training"]["seed"] != seed or manifest["smoke"] or not manifest["development_only"]:
                raise ValueError("Utility adapter does not match the declared development seed.")
            model = PeftModel.from_pretrained(load(), source / "C3/adapter").eval()
            adapted.append(measure(model.get_base_model(), directory / str(seed)))
            del model
            torch.cuda.empty_cache()
        summary["models"][key] = {name: {"frozen": values, "adapted": [run[name] for run in adapted],
            "paired_seed_intervals": [across_seed_interval([run[name][metric] - values[metric] for run in adapted])
                                      for metric in (0, 1)]} for name, values in frozen.items()}
        save_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
