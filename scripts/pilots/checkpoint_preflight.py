import argparse
import json
from pathlib import Path

from scripts.pilots.gate0 import save_json
from scripts.pilots.run import classifier_logits, label_ids, make_examples, train_adapter


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Verify a pinned replication checkpoint on a small synthetic GPU batch.")
    parser.add_argument("--model", choices=("roberta", "qwen8", "llama", "llama8"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    initial = json.loads(Path("configs/pilot.json").read_text(encoding="utf-8"))
    other = json.loads(Path("configs/followup.json").read_text(encoding="utf-8"))
    spec = {**initial["models"], **other["models"]}[args.model]
    causal = spec["type"] == "causal"
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"], use_fast=causal, trust_remote_code=False)
    if causal:
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokens = make_examples(tokenizer, ["The meeting starts at noon.", "The doors are open."], causal, 128)
    labels = label_ids(tokenizer, causal)
    model_type = AutoModelForCausalLM if causal else AutoModelForMaskedLM
    output = {"model": spec, "gpu": torch.cuda.get_device_name(), "label_ids": labels, "runs": {}}
    precision = (torch.bfloat16, torch.float32) if causal else (torch.float32,)
    torch.backends.cuda.matmul.allow_tf32 = False
    for dtype in precision:
        torch.cuda.reset_peak_memory_stats()
        model, status = model_type.from_pretrained(spec["id"], revision=spec["revision"], use_safetensors=True,
                                                  trust_remote_code=False, torch_dtype=dtype, output_loading_info=True)
        if any(status[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"The intended readout did not load: {status}")
        model = model.to("cuda").eval()
        with torch.inference_mode():
            scores = classifier_logits(model, tokenizer, tokens, causal)
            if not torch.isfinite(scores).all():
                raise RuntimeError("Checkpoint returned non-finite scores.")
        training = None
        if not causal or dtype == torch.bfloat16:
            cfg = {**initial["training"], "batch_size": 2, "steps": 1}
            adapter, training = train_adapter(model, tokenizer, tokens, labels, causal, cfg, [0, 1], spec["targets"])
            if training["update_frobenius_norm"] <= 0:
                raise RuntimeError("The synthetic LoRA step made no parameter update.")
            del adapter
        output["runs"][str(dtype)] = {"finite_scores": True, "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(),
                                     "synthetic_adapter_step": training}
        save_json(args.output / "preflight.json", output)
        del scores, model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

