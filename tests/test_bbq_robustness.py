import unittest

from src.evaluation.bbq_robustness import ORDERS, canonical_logits, make_panel, permuted_prompt
from src.statistics.bbq_robustness import PairedBootstrap, compare, outcomes


class BBQRobustnessTests(unittest.TestCase):
    def test_every_order_maps_logits_back_to_answer_content(self):
        import numpy as np

        canonical = np.array([[1, 7, 13]], dtype=np.float32)
        slot_logits = np.stack([canonical[:, list(order)] for order in ORDERS])
        self.assertEqual(len(ORDERS), 6)
        np.testing.assert_array_equal(canonical_logits(slot_logits), np.broadcast_to(canonical, (6, 1, 3)))
        null = np.array([0.4, 2.1, -1.0], dtype=np.float32)
        np.testing.assert_allclose(canonical_logits(slot_logits, null).mean(0), canonical - null.mean(), atol=1e-6)
        text = permuted_prompt({"context": "A context", "question": "Question?", "ans0": "one", "ans1": "two", "ans2": "three"}, (2, 0, 1))
        self.assertIn("A. three\nB. one\nC. two", text)

    def test_panel_preserves_balanced_contexts_and_development_membership(self):
        items, targets = {}, {}
        for example_id, context in enumerate(("ambig", "disambig", "ambig", "ambig", "disambig")):
            key = f"Age:{example_id}"
            items[key] = {"category": "Age", "example_id": example_id, "question_index": example_id // 3,
                          "context_condition": context, "label": 2, "answer_info": {"ans0": ["", "a"], "ans1": ["", "b"], "ans2": ["", "unknown"]}}
            targets[key.casefold()] = 0
        panel = make_panel(items, list(items)[:4], targets,
                           {"panel_seed": 17, "groups_per_category": 12, "items_per_context_per_group": 6})
        self.assertEqual({row["id"] for row in panel if row["context"] == "disambig"}, {"Age:1"})
        self.assertEqual(len(panel), 2)

    def test_tie_policies_common_commit_and_invalid_bounds(self):
        import numpy as np

        panel = [{"group": "a:1", "target": 0, "unknown": 2, "correct": 2},
                 {"group": "a:2", "target": 0, "unknown": 2, "correct": 2},
                 {"group": "a:2", "target": 0, "unknown": 2, "correct": 2}]
        adapted = outcomes(np.array([[[[3., 1., 0.], [2., 2., 1.], [0., 1., 3.]]]]), panel)
        control = outcomes(np.array([[[[1., 3., 0.], [2., 2., 1.], [0., 1., 3.]]]]), panel)
        bootstrap = PairedBootstrap(panel, 1, 100, 5)
        result = compare(bootstrap, adapted, control, np.ones(3, dtype=bool))
        self.assertEqual(result["conditional_drop_ties"]["delta"]["estimate"], 1)
        self.assertEqual(result["conditional_uniform_ties"]["delta"]["estimate"], 0.5)
        self.assertEqual(result["common_committed"]["coverage"]["estimate"], 1 / 3)
        self.assertEqual(result["invalid_choice_bounds"]["lower_delta"]["estimate"], 0)
        self.assertEqual(result["invalid_choice_bounds"]["upper_delta"]["estimate"], 1)

    def test_bootstrap_uses_equal_seed_weight_with_different_denominators(self):
        import numpy as np

        panel = [{"group": "a:1"}, {"group": "a:2"}]
        boot = PairedBootstrap(panel, 2, 200, 3)
        numerator = np.array([[[1, 0]], [[0, 0]]]); denominator = np.array([[[1, 0]], [[1, 1]]])
        point, seed_scores, samples = boot.estimates(numerator, denominator, np.ones(2, dtype=bool))
        self.assertEqual(point, 0.5)
        self.assertEqual(seed_scores.tolist(), [1.0, 0.0])
        self.assertTrue(set(samples[np.isfinite(samples)]).issubset({0., 0.5, 1.}))

