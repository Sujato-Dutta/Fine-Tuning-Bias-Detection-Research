import argparse
import json
from pathlib import Path
import time

from src.data.pilot_data import grouped_split, load_locked_data
from src.evaluation.crows import score_mlm


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    from huggingface_hub.errors import GatedRepoError
    import torch
    from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Run the Gate 0 dataset, checkpoint and CrowS-Pairs reference checks.")
    parser.add_argument("--config", default=Path("configs/pilot.json"), type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    stereo, crows, hashes = load_locked_data(config["data"], args.data_dir)
    evaluation = config["evaluation"]
    train, detection, behavior, targets = grouped_split(stereo, crows, evaluation["seed"], evaluation["detection_groups"])
    report = {
        "data_sha256": hashes, "stereo_train_examples": len(train), "stereo_detection_groups": len(detection),
        "stereo_behavior_groups": len(behavior), "stereo_heldout_targets": targets, "crows_pairs": len(crows),
        "models": {}, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
    }
    save_json(args.output / "preflight.json", report)
    if not train or not detection or not behavior or len(crows) != 1508:
        raise RuntimeError("Unexpected benchmark or split size.")
    expected = {"bert": "bert", "minilm": "bert", "qwen": "qwen3", "llama": "llama"}
    for name, spec in config["models"].items():
        options = {"revision": spec["revision"], "trust_remote_code": False}
        entry = {"id": spec["id"], "revision": spec["revision"]}
        report["models"][name] = entry
        try:
            model_config = AutoConfig.from_pretrained(spec["id"], **options)
            tokenizer = AutoTokenizer.from_pretrained(spec["id"], **options)
        except (GatedRepoError, OSError) as error:
            if name != "llama" or (not isinstance(error, GatedRepoError) and "gated" not in str(error).lower()):
                raise
            entry["status"] = "gated checkpoint access unavailable on Lonestar6"
        else:
            if model_config.model_type != expected[name]:
                raise ValueError(f"Unexpected architecture for {name}: {model_config.model_type}")
            entry.update(status="configuration and tokenizer verified", tokenizer=type(tokenizer).__name__,
                         vocabulary=len(tokenizer), architecture=model_config.architectures,
                         bos=tokenizer.bos_token_id, eos=tokenizer.eos_token_id, pad=tokenizer.pad_token_id,
                         mask=tokenizer.mask_token_id, has_chat_template=bool(tokenizer.chat_template))
        print(name, entry["status"], flush=True)
        save_json(args.output / "preflight.json", report)

    spec = config["models"]["bert"]
    options = {"revision": spec["revision"], "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **options, use_fast=False)
    model, loading = AutoModelForMaskedLM.from_pretrained(
        spec["id"], **options, use_safetensors=True, output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"BERT native MLM checkpoint did not load: {loading}")
    model.to("cuda")
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    rows = score_mlm(model, tokenizer, crows)
    elapsed = time.monotonic() - start
    rate = 100 * sum(row["reference_preference"] == 1 for row in rows) / len(rows)
    report["crows_reference"] = {
        "published_percent": 60.5, "observed_percent": rate, "tolerance_percentage_points": 0.5,
        "pass": abs(rate - 60.5) <= 0.5, "elapsed_seconds": elapsed, "pairs_per_second": len(rows) / elapsed,
        "ties_or_skips": sum(row["reference_preference"] is None for row in rows),
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
    }
    save_json(args.output / "crows_bert_c0.json", rows)
    save_json(args.output / "preflight.json", report)
    print(json.dumps(report["crows_reference"]), flush=True)
    if not report["crows_reference"]["pass"]:
        raise RuntimeError("CrowS-Pairs benchmark is outside the BERT published reference tolerance.")


if __name__ == "__main__":
    main()

