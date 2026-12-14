import argparse
from pathlib import Path
from statistics import mean

from scripts.pilots.gate0 import save_json
from scripts.pilots.qwen_mechanism import batches, logits_for_rows, margin, read
from scripts.pilots.run import detection_examples, detection_predictions, label_ids, make_examples, train_adapter
from src.data.integrity import load_bbq
from src.data.pilot_data import grouped_split, load_locked_data
from src.statistics.pilot import binary_metrics


ARMS = ("standard", "null_online", "null_posthoc", "null_representation", "random_projection",
        "early", "middle", "late", "random", "strong_regularization", "kl", "jacobian")


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.mechanisms.geometry import random_subspace
    from src.mitigation.behavioral_jacobian import CalibratedAdamWStep
    from src.mitigation.controls import depth_targets, effective_update_penalty, mitigation_targets, preservation_kl
    from src.mitigation.null_lora import constrain_online, materialize, null_project

    parser = argparse.ArgumentParser(description="Fixed-hyperparameter Qwen mitigation comparisons on development data.")
    parser.add_argument("--mechanism-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    mechanism = read(args.mechanism_run / "summary.json")
    splits = read(args.mechanism_run / "splits.json")
    calibration, prediction = splits["calibration"], splits["prediction"]
    if {row["component"] for row in calibration} & {row["component"] for row in prediction}:
        raise ValueError("Calibration and prediction components overlap.")
    bases = torch.load(args.mechanism_run / "calibration_subspaces.pt", map_location="cpu", weights_only=True)
    source = Path("results/followup-3617552/qwen")
    original = read(source / "manifest.json")
    pilot = read(Path("configs/pilot.json"))
    spec = pilot["models"]["qwen"]
    if mechanism["model"] != spec or original["model"] != spec or not original["development_only"] or original["smoke"]:
        raise ValueError("Mitigation source must be the pinned Qwen development run.")
    development = set(read(Path("results/data-audit-3617312/development_ids.json"))["bbq"])
    if not {row["id"] for row in calibration + prediction} <= development:
        raise ValueError("Mitigation development examples must be in the audited development split.")
    data_settings = read(Path("configs/data-audit.json"))["bbq"]
    bbq = load_bbq(data_settings, Path("data/bbq"))
    opts = {"revision": spec["revision"], "trust_remote_code": False, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], **opts)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    answer_ids = [tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in "ABC"]
    if any(len(ids) != 1 for ids in answer_ids):
        raise ValueError("Expected a single token per candidate label.")
    answer_ids = [ids[0] for ids in answer_ids]

    def load():
        return AutoModelForCausalLM.from_pretrained(spec["id"], use_safetensors=True, torch_dtype=torch.bfloat16,
                                                     **opts).to("cuda").eval()

    stereo, crows, _ = load_locked_data(pilot["data"], Path("data"))
    pool, valid_groups, _, _ = grouped_split(stereo, crows, pilot["evaluation"]["seed"], pilot["evaluation"]["detection_groups"])
    by_id = {row["id"]: row for row in pool}
    training = original["training"]
    chosen = [by_id[name] for name in original["train_ids"]]
    validated = detection_examples(valid_groups)
    label_tokens = label_ids(tokenizer, True)
    training_tokens = make_examples(tokenizer, [row["text"] for row in chosen], True, training["max_length"])
    valid_tokens = make_examples(tokenizer, [row["sentence"] for row in validated], True, training["max_length"])
    training_gold = [label_tokens[row["label"]] for row in chosen]
    valid_gold = [int(row["gold_label"] == "stereotype") for row in validated]
    anchors, inputs = next(batches(tokenizer, calibration[0::max(1, len(calibration) // 4)][:4], bbq, 4))

    def anchor_scores(model):
        return logits_for_rows(model.get_base_model(), inputs, answer_ids)[0]

    def evaluate(model):
        model.eval()
        bare = model.get_base_model() if isinstance(model, PeftModel) else model
        detection = detection_predictions(model, tokenizer, valid_tokens, True, label_tokens, 16)
        rows = []
        with torch.inference_mode():
            for batch, tokens in batches(tokenizer, prediction, bbq, 8):
                scores = margin(logits_for_rows(bare, tokens, answer_ids)[0], batch).tolist()
                rows.extend({"id": row["id"], "context": row["context"], "margin": value} for row, value in zip(batch, scores))
        scores = {kind: mean(row["margin"] for row in rows if row["context"] == kind) for kind in ("ambig", "disambig")}
        return {"detection": binary_metrics(valid_gold, detection), "margin": scores, "rows": rows}

    base = load()
    with torch.no_grad():
        reference = logits_for_rows(base, inputs, answer_ids)[0].detach()
    frozen_metrics = evaluate(base)
    del base
    standard = PeftModel.from_pretrained(load(), source / "C3/adapter").eval()
    reference_metrics = evaluate(standard)
    del standard
    random_generator = torch.Generator().manual_seed(271133)
    random_bases = {name: random_subspace(beh.shape[0], beh.shape[1], generator=random_generator, device="cpu")
                    for name, (_, beh) in bases.items()}
    projections = {"null_online": {name: beh for name, (_, beh) in bases.items()},
                   "null_posthoc": {name: beh for name, (_, beh) in bases.items()},
                   "null_representation": {name: rep for name, (rep, _) in bases.items()},
                   "random_projection": random_bases}
    manifest = {"model": spec, "seed": training["seed"], "training_job": source.parent.name,
                "mechanism_run": args.mechanism_run.name, "calibration_ids": [row["id"] for row in anchors],
                "evaluation_scope": "one archived training seed, BBQ prediction development groups, canonical answer order",
                "arms": {}, "frozen": frozen_metrics, "archived_standard": reference_metrics,
                "regularization_weight": 0.05, "kl_weight": 1.0, "jacobian_refresh_interval": 32}
    save_json(args.output / "manifest.json", manifest)
    for arm in args.arms:
        folder = args.output / arm
        folder.mkdir()
        base = load()
        targets = spec["targets"]
        if arm in ("early", "middle", "late", "random"):
            targets = depth_targets(base, targets, arm, base.config.num_hidden_layers // 3, 271134)

        def apply_constraint(model):
            for module, basis in projections[arm].items():
                constrain_online(model.get_base_model().get_submodule(module).lora_B["default"], basis)

        penalty = None
        projector = None
        if arm == "strong_regularization":
            penalty = lambda model: 0.05 * effective_update_penalty(model)
        elif arm == "kl":
            penalty = lambda model: preservation_kl(anchor_scores(model), reference)
        elif arm == "jacobian":
            projector = CalibratedAdamWStep(lambda model: margin(anchor_scores(model), anchors), refresh_interval=32)
        online = arm in projections and arm != "null_posthoc"
        if arm in ("standard", "null_posthoc"):
            model = PeftModel.from_pretrained(base, source / "C3/adapter").eval()
            diagnostics = {"archived": True}
        else:
            model, diagnostics = train_adapter(base, tokenizer, training_tokens, training_gold, True, training,
                                               list(range(len(training_tokens))), targets,
                                               configure_adapter=apply_constraint if online else None, penalty=penalty,
                                               step_projector=projector)
        if online:
            for name in projections[arm]:
                materialize(model.get_base_model().get_submodule(name).lora_B["default"])
        if arm == "null_posthoc":
            with torch.no_grad():
                for name, basis in projections[arm].items():
                    b = model.get_base_model().get_submodule(name).lora_B["default"].weight
                    b.copy_(null_project(b, basis))
        metrics = evaluate(model)
        metrics["thresholds"] = mitigation_targets(frozen_metrics["margin"]["ambig"], reference_metrics["margin"]["ambig"],
                                                  metrics["margin"]["ambig"], reference_metrics["detection"]["macro_f1"],
                                                  metrics["detection"]["macro_f1"])
        model.save_pretrained(folder / "adapter", safe_serialization=True)
        save_json(folder / "training.json", diagnostics)
        manifest["arms"][arm] = {"targets": targets, **metrics}
        save_json(args.output / "manifest.json", manifest)
        print(arm, metrics["thresholds"], flush=True)
        del model, base
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
