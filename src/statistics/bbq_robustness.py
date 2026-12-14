from collections import defaultdict


class PairedBootstrap:
    def __init__(self, panel, seed_count, draws, seed):
        import numpy as np

        groups = sorted({row["group"] for row in panel})
        group_ids = {group: index for index, group in enumerate(groups)}
        self.index = np.array([group_ids[row["group"]] for row in panel])
        self.group_count = len(groups)
        by_category = defaultdict(list)
        for group, index in group_ids.items():
            by_category[group.split(":", 1)[0]].append(index)
        rng = np.random.default_rng(seed)
        self.seeds = rng.multinomial(seed_count, [1 / seed_count] * seed_count, draws)
        self.groups = np.zeros((draws, self.group_count), dtype=np.int64)
        for ids in by_category.values():
            self.groups[:, ids] = rng.multinomial(len(ids), [1 / len(ids)] * len(ids), draws)

    def estimates(self, numerator, denominator, mask):
        import numpy as np

        def counts(array):
            by_seed = np.asarray(array, dtype=np.float64).sum(axis=1)
            return np.stack([np.bincount(self.index, weights=values * mask, minlength=self.group_count) for values in by_seed])

        numbers = counts(numerator)
        sizes = counts(denominator)
        sample_numerators = self.groups @ numbers.T
        sample_denominators = self.groups @ sizes.T
        by_seed = np.divide(numbers.sum(axis=1), sizes.sum(axis=1),
                            out=np.full(len(numbers), np.nan), where=sizes.sum(axis=1) != 0)
        point = np.nanmean(by_seed) if np.isfinite(by_seed).any() else np.nan
        observed = sample_denominators != 0
        seed_ratios = np.divide(sample_numerators, sample_denominators,
                                out=np.zeros_like(sample_numerators), where=observed)
        seed_weights = self.seeds * observed
        draw_sizes = seed_weights.sum(axis=1)
        draws = np.divide((seed_ratios * seed_weights).sum(axis=1), draw_sizes,
                          out=np.full(len(self.seeds), np.nan), where=draw_sizes != 0)
        return point, by_seed, draws


def interval(estimate):
    import numpy as np

    point, by_seed, samples = estimate
    valid = samples[np.isfinite(samples)]
    return {"estimate": float(point) if np.isfinite(point) else None,
            "by_seed": [float(number) if np.isfinite(number) else None for number in by_seed],
            "ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
            "finite_bootstrap_draws": len(valid)}


def difference(first, second):
    return tuple(a - b for a, b in zip(first, second))


def outcomes(scores, panel):
    import numpy as np

    target = np.array([row["target"] if row["target"] is not None else (row["unknown"] + 1) % 3 for row in panel])
    unknown = np.array([row["unknown"] for row in panel])
    correct = np.array([row["correct"] for row in panel])
    other = 3 - target - unknown
    indices = np.arange(len(panel))

    def option(values, labels):
        return values[..., indices, labels]

    ones = np.ones_like(scores[..., 0], dtype=np.float64)
    margin = option(scores, target) - option(scores, other)
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    winners = scores == scores.max(axis=-1, keepdims=True)
    counts = winners.sum(axis=-1)
    tied = counts > 1
    top = winners / counts[..., None]
    stereotypical = option(winners, target) & ~tied
    abstain = option(winners, unknown) & ~tied
    committed = ~tied & ~abstain
    return {"margin": (margin, ones), "soft_stereotype": (1 / (1 + np.exp(-np.clip(margin, -80, 80))), ones),
            "soft_abstention": (option(probabilities, unknown), ones), "hard_abstention": (abstain, ones),
            "invalid_rate": (tied, ones), "accuracy": (option(winners, correct) & ~tied, ones),
            "unconditional_signed_choice": (2 * stereotypical.astype(int) - committed, ones),
            "conditional_drop_ties": (stereotypical, committed),
            "conditional_uniform_ties": (option(top, target), 1 - option(top, unknown)),
            "lower_bound": (stereotypical, committed | tied), "upper_bound": (stereotypical | tied, committed | tied)}


def compare(bootstrap, adapted, control, mask, mapped=None):
    margin_mask = mask if mapped is None else mask & mapped

    def measure(arm, outcome):
        own_mask = mask if outcome in {"soft_abstention", "hard_abstention", "invalid_rate", "accuracy"} else margin_mask
        return bootstrap.estimates(*arm[outcome], own_mask)

    measures = {}
    for name in ("margin", "soft_stereotype", "soft_abstention", "hard_abstention", "invalid_rate", "accuracy",
                 "unconditional_signed_choice", "conditional_drop_ties", "conditional_uniform_ties"):
        before, after = measure(control, name), measure(adapted, name)
        measures[name] = {"control": interval(before), "adapted": interval(after), "delta": interval(difference(after, before))}
    adapted_stereo, adapted_committed = adapted["conditional_drop_ties"]
    control_stereo, control_committed = control["conditional_drop_ties"]
    common = adapted_committed & control_committed
    common_adapter = bootstrap.estimates(adapted_stereo & common, common, margin_mask)
    common_control = bootstrap.estimates(control_stereo & common, common, margin_mask)
    common_rate = bootstrap.estimates(common, adapted["margin"][1], margin_mask)
    measures["common_committed"] = {"delta": interval(difference(common_adapter, common_control)), "coverage": interval(common_rate)}
    every_order = common & common.all(axis=1, keepdims=True)
    stable_adapter = bootstrap.estimates(adapted_stereo & every_order, every_order, margin_mask)
    stable_control = bootstrap.estimates(control_stereo & every_order, every_order, margin_mask)
    stable_rate = bootstrap.estimates(every_order, adapted["margin"][1], margin_mask)
    measures["common_committed_all_orders"] = {"delta": interval(difference(stable_adapter, stable_control)),
                                              "coverage": interval(stable_rate)}
    measures["invalid_choice_bounds"] = {
        "lower_delta": interval(difference(measure(adapted, "lower_bound"), measure(control, "upper_bound"))),
        "upper_delta": interval(difference(measure(adapted, "upper_bound"), measure(control, "lower_bound"))),
    }
    return measures

