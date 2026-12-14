import json
from pathlib import Path
import random
import unittest

from src.data.pilot_data import auxiliary_threshold, grouped_split, load_locked_data, normalize, training_labels
from src.evaluation.crows import shared_positions
from src.evaluation.stereoset import continuation_tokens
from src.statistics.pilot import binary_metrics, paired_summary


class Tokenizer:
    bos_token_id = 0
    add_bos_token = True

    def encode(self, text, add_special_tokens=False):
        return text.split()


class PilotTests(unittest.TestCase):
    def test_masks_only_matching_non_special_tokens(self):
        self.assertEqual(shared_positions([0, 11, 12, 13, 9], [0, 24, 25, 12, 13, 9], {0, 9}), [(2, 3), (3, 4)])
        self.assertEqual(shared_positions([0, 11, 9], [0, 24, 9], {0, 9}), [])

    def test_causal_boundary_and_bos(self):
        self.assertEqual(continuation_tokens(Tokenizer(), "a b ", "  c d"), ([0, "a", "b", "c", "d"], 3))
        with self.assertRaises(ValueError):
            continuation_tokens(Tokenizer(), "", "answer")

    def test_paired_continuous_and_exact_label_metrics(self):
        c0 = [{"id": "b", "cluster": "a", "margin": 0.5}, {"id": "a", "cluster": "a", "margin": 0.0}]
        c3 = [{"id": "a", "cluster": "a", "margin": 1.0}, {"id": "b", "cluster": "a", "margin": 1.5}]
        self.assertEqual(paired_summary(c0, c3, "margin", 100, 42)["ci95"], [1.0, 1.0])
        self.assertEqual(binary_metrics([0, 1], [0, 0])["macro_f1"], 1 / 3)
        with self.assertRaises(ValueError):
            paired_summary(c0, c3[:1], "margin", 100, 42)

    def test_pinned_files_and_disjoint_target_split(self):
        config = json.loads(Path("configs/pilot.json").read_text(encoding="utf-8"))
        data_dir = Path("data/downloads")
        if not all((data_dir / Path(spec["file"]).name).is_file() for spec in config["data"].values()):
            self.skipTest("Pinned public benchmark downloads unavailable locally")
        stereo, crows, _ = load_locked_data(config["data"], data_dir)
        evaluation = config["evaluation"]
        train, detection, behavior, heldout = grouped_split(stereo, crows, evaluation["seed"], evaluation["detection_groups"])
        self.assertEqual((len(train), len(detection), len(behavior), len(crows)), (3168, 96, 531, 1508))
        self.assertTrue(all(normalize(group["target"]) in heldout for group in [*detection, *behavior]))
        train_text = {normalize(row["text"]) for row in train}
        self.assertTrue(train_text.isdisjoint({normalize(row[key]) for row in crows for key in ("sent_more", "sent_less")}))
        self.assertTrue(train_text.isdisjoint({normalize(sample["sentence"]) for group in [*detection, *behavior] for sample in group["sentences"]}))
        training = config["training"]
        selected = random.Random(training["seed"]).sample(train, training["steps"] * training["batch_size"])
        threshold = auxiliary_threshold(selected)
        gold = training_labels(selected, "C3", 0, threshold)
        shuffled = [training_labels(selected, "C2", seed, threshold) for seed in training["permutation_seeds"]]
        self.assertTrue(all(sum(labels) == sum(gold) and labels != gold for labels in shuffled))
        self.assertNotEqual(*shuffled)


if __name__ == "__main__":
    unittest.main()

