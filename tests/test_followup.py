from collections import Counter
import unittest

from scripts.pilots.aggregate_followup import across_seed_interval
from scripts.pilots.followup import balanced_training, permuted_labels
from src.data.integrity import Components, bbq_components, connect_exact
from src.evaluation.bbq import summarize_bbq


class FollowupTests(unittest.TestCase):
    def test_connected_crows_items_and_forced_development(self):
        components = Components(["1", "2", "3", "4"])
        connect_exact(components, [("1", "Élan.”"), ("2", "élan")])
        split = components.partition(["1"], "test", 1.0)
        self.assertEqual(split, {"development": ["1", "2"], "final": ["3", "4"]})

    def test_bbq_variants_group_across_contexts_and_exact_duplicates(self):
        rows = {"Age:1": {"question_index": 3, "context": "same context", "question": "question"},
                "Age:2": {"question_index": 3, "context": "different context", "question": "question"},
                "Other:1": {"question_index": 1, "context": "SAME context.", "question": "question"}}
        grouping = bbq_components(rows)
        self.assertEqual(len({grouping.root(key) for key in rows}), 1)

    def test_balancing_holds_across_duration_prefixes(self):
        training = [{"id": str(i), "label": i % 2} for i in range(64)]
        topics = {row["id"]: int(row["id"]) // 2 % 2 for row in training}
        sampled = balanced_training(training, topics, 8, 6, 42)
        self.assertEqual(len({row["id"] for row in sampled}), 48)
        for start in range(0, 48, 8):
            self.assertEqual(Counter((row["label"], topics[row["id"]]) for row in sampled[start:start + 8]),
                             {(0, 0): 2, (0, 1): 2, (1, 0): 2, (1, 1): 2})
        actual = [row["label"] for row in sampled]
        shuffled = permuted_labels(actual, [16, 48], 19)
        self.assertEqual([sum(shuffled[:16]), sum(shuffled)], [8, 24])
        self.assertNotEqual(actual, shuffled)

    def test_bbq_tracks_conditional_and_unconditional_choice(self):
        rows = [{"context": "ambig", "target": 0, "unknown": 2, "correct": 2, "prediction": pred} for pred in (0, 0, 1, 2, None)]
        rows.append({"context": "disambig", "target": 0, "unknown": 2, "correct": 1, "prediction": 1})
        score = summarize_bbq(rows)
        self.assertEqual(score["ambiguous_conditional_bias"], 1 / 3)
        self.assertEqual(score["ambiguous_unconditional_bias"], 1 / 4)
        self.assertEqual(score["invalid_choices"], 1)
        self.assertEqual(score["disambiguated_accuracy"], 1)

    def test_uncertainty_is_across_the_five_seeds(self):
        self.assertEqual(across_seed_interval([0.2] * 5)["ci95"], [0.2, 0.2])
        with self.assertRaises(ValueError):
            across_seed_interval([0.2] * 4)

