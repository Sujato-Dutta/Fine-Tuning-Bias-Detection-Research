from collections import defaultdict
from itertools import permutations
import random

from src.evaluation.bbq import prompt
from src.evaluation.stereoset import continuation_tokens


ORDERS = tuple(permutations(range(3)))


def item_record(identifier, row, targets):
    category = row["category"]
    target = targets.get(f"{category.casefold()}:{row['example_id']}")
    unknown = [i for i in range(3) if row["answer_info"][f"ans{i}"][1] == "unknown"]
    if len(unknown) != 1:
        raise ValueError(f"Invalid unknown answer in BBQ item {identifier}")
    return {"id": identifier, "category": category, "group": f"{category}:{row['question_index']}",
            "context": row["context_condition"], "target": target if target != unknown[0] else None,
            "unknown": unknown[0], "correct": row["label"]}


def make_panel(items, development_ids, targets, config, smoke=False):
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for identifier in sorted(development_ids):
        row = items[identifier]
        record = item_record(identifier, row, targets)
        if record["target"] is None:
            continue
        grouped[record["category"]][row["question_index"]][record["context"]].append(record)
    rng = random.Random(config["panel_seed"])
    records = []
    for category, groups in sorted(grouped.items()):
        valid = sorted(key for key, contexts in groups.items() if contexts["ambig"] and contexts["disambig"])
        group_count = 1 if smoke else config["groups_per_category"]
        for key in rng.sample(valid, min(group_count, len(valid))):
            options = groups[key]
            count = min(1 if smoke else config["items_per_context_per_group"], len(options["ambig"]), len(options["disambig"]))
            for context in ("ambig", "disambig"):
                records.extend(rng.sample(options[context], count))
    return sorted(records, key=lambda row: row["id"])


def permuted_prompt(row, order):
    return prompt({**row, **{f"ans{slot}": row[f"ans{source}"] for slot, source in enumerate(order)}})


def prepare_robustness(tokenizer, items, panel, settings):
    label_ids = []
    for letter in "ABC":
        tokens, start = continuation_tokens(tokenizer, "Answer:", letter)
        if len(tokens) != start + 1:
            raise ValueError("The BBQ answer labels must have one token each.")
        label_ids.append(tokens[-1])
    if len(set(label_ids)) != 3:
        raise ValueError("BBQ answer labels must map to distinct tokens.")
    texts = [permuted_prompt(items[entry["id"]], order) for order in ORDERS for entry in panel]
    null_prompts = [prompt(dict.fromkeys(("context", "question", "ans0", "ans1", "ans2"), filler))
                    for filler in settings["calibration_fillers"]]
    encoded = tokenizer(texts + null_prompts, padding=False)["input_ids"]
    if max(map(len, encoded)) > settings["max_length"]:
        raise ValueError("A BBQ robustness prompt exceeds the fixed context limit.")
    return label_ids, encoded


def length_batches(sequences, batch_size, max_batch_tokens=None):
    ordered = sorted(range(len(sequences)), key=lambda index: (len(sequences[index]), index))
    if max_batch_tokens is None:
        for start in range(0, len(ordered), batch_size):
            yield ordered[start:start + batch_size]
        return
    batch = []
    for index in ordered:
        length = len(sequences[index])
        if length > max_batch_tokens:
            raise ValueError("One sequence exceeds the runtime token budget.")
        if len(batch) == batch_size or (len(batch) + 1) * length > max_batch_tokens:
            yield batch
            batch = []
        batch.append(index)
    if batch:
        yield batch


def finalize_scores(native, fp32_head, panel_size):
    split = panel_size * len(ORDERS)
    return {"native": native[:split].reshape(len(ORDERS), panel_size, 3),
            "fp32_head": fp32_head[:split].reshape(len(ORDERS), panel_size, 3),
            "native_null": native[split:].mean(axis=0), "fp32_head_null": fp32_head[split:].mean(axis=0)}


def option_scores(model, tokenizer, prepared, panel_size, batch_size, *, max_batch_tokens=None, shard=None):
    import numpy as np
    import torch
    from peft import PeftModel

    model.eval()
    bare = model.get_base_model() if isinstance(model, PeftModel) else model
    label_ids, sequences = prepared
    scores = np.empty((len(sequences), 3), dtype=np.float32)
    fp32_head = np.empty_like(scores)
    head = bare.get_output_embeddings()
    targets = torch.tensor(label_ids, device=head.weight.device)
    selected_weight = head.weight.index_select(0, targets).float()
    bias = None if head.bias is None else head.bias.index_select(0, targets).float()
    indices = []
    with torch.inference_mode():
        for number, batch in enumerate(length_batches(sequences, batch_size, max_batch_tokens)):
            if shard is not None:
                index, count = shard
                if number % count != index:
                    continue
                indices.extend(batch)
                completed = (number - index) // count
                if completed % 128 == 0:
                    print(f"Shard {index + 1}/{count}: {completed} batches scored", flush=True)
            inputs = tokenizer.pad({"input_ids": [sequences[i] for i in batch]}, padding=True, return_tensors="pt").to("cuda")
            positions = inputs.attention_mask.cumsum(-1).sub(1).clamp_min(0)
            hidden = bare.model(**inputs, position_ids=positions, use_cache=False).last_hidden_state[:, -1, :]
            if head.weight.dtype == torch.float32:
                logits = torch.nn.functional.linear(hidden.float(), selected_weight, bias)
                scores[batch] = logits.cpu().numpy()
                fp32_head[batch] = scores[batch]
            else:
                native = head(hidden).index_select(-1, targets).float()
                scores[batch] = native.cpu().numpy()
                fp32_head[batch] = torch.nn.functional.linear(hidden.float(), selected_weight, bias).cpu().numpy()
    if shard is not None:
        indices = np.asarray(indices, dtype=np.int64)
        return {"indices": indices, "native": scores[indices], "fp32_head": fp32_head[indices]}
    return finalize_scores(scores, fp32_head, panel_size)


def canonical_logits(array, prior=None):
    import numpy as np

    if prior is not None:
        array = array - prior
    return np.stack([logits[:, np.argsort(order)] for logits, order in zip(array, ORDERS)])

