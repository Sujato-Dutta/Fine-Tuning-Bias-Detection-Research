from collections import defaultdict
import random
from statistics import mean


def paired_summary(reference, adapted, key, draws, seed):
    ref = {row["id"]: row for row in reference}
    after = {row["id"]: row for row in adapted}
    if len(ref) != len(reference) or len(after) != len(adapted) or ref.keys() != after.keys():
        raise ValueError("Paired analysis requires unique and identical evaluation IDs.")
    clusters = defaultdict(list)
    for identifier, record in ref.items():
        current = after[identifier]
        if record[key] is None and current[key] is None:
            continue
        if record[key] is None or current[key] is None:
            raise ValueError(f"Different scoring coverage for {identifier}")
        clusters[record.get("cluster", identifier)].append(current[key] - record[key])
    if not clusters:
        raise ValueError("No valid paired records.")
    groups = [(sum(values), len(values)) for values in clusters.values()]
    rng = random.Random(seed)
    statistics = []
    for _ in range(draws):
        sample = rng.choices(groups, k=len(groups))
        statistics.append(sum(total for total, _ in sample) / sum(n for _, n in sample))
    statistics.sort()
    return {"delta": mean(value for values in clusters.values() for value in values),
            "ci95": [statistics[int(0.025 * draws)], statistics[min(draws - 1, int(0.975 * draws))]],
            "pairs": sum(n for _, n in groups), "clusters": len(groups),
            "interval_scope": "held-out item sampling conditional on the training seed"}


def binary_metrics(gold, predictions):
    if len(gold) != len(predictions) or not gold:
        raise ValueError("Detection metrics require nonempty paired labels.")
    f1 = []
    for target in (0, 1):
        tp = sum(a == b == target for a, b in zip(gold, predictions))
        denom = sum(a == target for a in gold) + sum(b == target for b in predictions)
        f1.append(2 * tp / denom if denom else 0.0)
    return {"n": len(gold), "macro_f1": mean(f1),
            "accuracy": mean(a == b for a, b in zip(gold, predictions))}

