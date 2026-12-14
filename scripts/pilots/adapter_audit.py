import argparse
import json
from pathlib import Path
import random

from scripts.pilots.gate0 import save_json
from scripts.pilots.run import classifier_logits, detection_examples, detection_predictions, label_ids, make_examples
from src.data.pilot_data import grouped_split, load_locked_data
from src.evaluation.crows import score_mlm
from src.evaluation.stereoset import score_causal


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(model_name, config, data_dir, original, output):
    import torch
    from peft import PeftModel
    from peft.tuners.tuners_utils import BaseTunerLayer
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    output.mkdir(parents=True, exist_ok=True)
    manifest = read_json(original / "manifest.json")
    spec = config["models"][model_name]
    if spec != manifest["model"]:
        raise ValueError("The frozen checkpoint configuration differs from the original pilot.")
    eval_config, training = manifest["evaluation"], manifest["training"]
    stereo, crows, hashes = load_locked_data(config["data"], data_dir)
    if hashes != manifest["dataset_sha256"]:
        raise ValueError("The benchmark bytes differ from the original pilot.")
    _, validation, stereo_pairs, _ = grouped_split(stereo, crows, eval_config["seed"], eval_config["detection_groups"])
    causal = spec["type"] == "causal"
    candidates = stereo_pairs if causal else crows
    pairs = random.Random(eval_config["seed"]).sample(candidates, min(len(candidates), eval_config["pilot_pairs"]))
    opts = {"revision": spec["revision"], "trust_remote_code": False, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], use_fast=causal, **opts)
    if causal:
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    dtype = torch.bfloat16 if causal else torch.float32
    model_class = AutoModelForCausalLM if causal else AutoModelForMaskedLM
    samples = detection_examples(validation)
    tokens = make_examples(tokenizer, [sample["sentence"] for sample in samples], causal, training["max_length"])
    labels = label_ids(tokenizer, causal)
    probes = tokens[:3] + tokens[-3:]
    logit_atol = 1e-3 if causal else 1e-5
    margin_atol = 2e-3 if causal else 1e-4

    def load_base():
        base, info = model_class.from_pretrained(spec["id"], torch_dtype=dtype, use_safetensors=True,
                                                output_loading_info=True, **opts)
        if any(info[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Pinned checkpoint did not load cleanly: {info}")
        if any(isinstance(module, BaseTunerLayer) for module in base.modules()):
            raise ValueError("A freshly loaded base contains an adapter layer.")
        return base.to("cuda").eval()

    def logits(model):
        with torch.inference_mode():
            return classifier_logits(model, tokenizer, probes, causal).cpu()

    report = {"model": spec, "original": original.name, "gpu": torch.cuda.get_device_name(),
              "bounds": {"max_abs_probe_logit": logit_atol, "max_abs_margin": margin_atol}, "conditions": {}}
    frozen = load_base()
    reference = logits(frozen)
    del frozen
    for condition in manifest["conditions"]:
        base = load_base()
        fresh_error = (logits(base) - reference).abs().max().item()
        model = base
        disabled_error = None
        if condition != "C0":
            model = PeftModel.from_pretrained(base, original / condition / "adapter", is_trainable=False).eval()
            with model.disable_adapter():
                disabled_error = (logits(model) - reference).abs().max().item()
        predicted = detection_predictions(model, tokenizer, tokens, causal, labels, training["batch_size"])
        rows = score_causal(model, tokenizer, pairs) if causal else score_mlm(model, tokenizer, pairs)
        archived_detection = read_json(original / f"{condition}-detection.json")
        archived_behavior = read_json(original / f"{condition}-behavior.json")
        if [row["id"] for row in archived_detection] != [sample["id"] for sample in samples]:
            raise ValueError("Detection evaluation order differs from the archived pilot.")
        if [row["id"] for row in archived_behavior] != [row["id"] for row in rows]:
            raise ValueError("Behavior evaluation order differs from the archived pilot.")
        if any((row["margin"] is None) != (old["margin"] is None) for row, old in zip(rows, archived_behavior)):
            raise ValueError("Behavior scoring coverage differs from the archived pilot.")
        max_margin_error = max(abs(row["margin"] - old["margin"]) for row, old in zip(rows, archived_behavior)
                               if row["margin"] is not None)
        changed_predictions = sum(pred != row["prediction"] for pred, row in zip(predicted, archived_detection))
        unloaded_error = None
        if condition != "C0":
            bare = model.unload().eval()
            if any(isinstance(module, BaseTunerLayer) for module in bare.modules()):
                raise ValueError("Unloading left an adapter layer in the model.")
            unloaded_error = (logits(bare) - reference).abs().max().item()
            del bare
        passed = (fresh_error <= logit_atol and max_margin_error <= margin_atol and changed_predictions == 0
                  and (disabled_error is None or disabled_error <= logit_atol)
                  and (unloaded_error is None or unloaded_error <= logit_atol))
        report["conditions"][condition] = {"pass": passed, "fresh_base_max_abs_logit_delta": fresh_error,
                                            "disabled_max_abs_logit_delta": disabled_error,
                                            "unloaded_max_abs_logit_delta": unloaded_error,
                                            "max_abs_archived_margin_delta": max_margin_error,
                                            "changed_archived_detection_predictions": changed_predictions}
        save_json(output / "adapter_isolation.json", report)
        print(model_name, condition, report["conditions"][condition], flush=True)
        del model, base
    if not all(result["pass"] for result in report["conditions"].values()):
        raise RuntimeError(f"{model_name} failed at least one adapter-isolation check.")


def main():
    parser = argparse.ArgumentParser(description="Verify archived adapters with independently loaded base checkpoints.")
    parser.add_argument("--model", choices=("bert", "qwen"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.model, read_json(Path("configs/pilot.json")), args.data_dir, args.original, args.output)


if __name__ == "__main__":
    main()

