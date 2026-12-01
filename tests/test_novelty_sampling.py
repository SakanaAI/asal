"""Tests for the issue #47 novelty-score reliability analysis (numpy only)."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.analyze_novelty_sampling import (best_of_n_by_noise, first_last_similarity, load_runs,
                                              mean_consecutive_similarity, mean_similarity_to_all_earlier,
                                              oe_loss, reliability, spearman, world_effect_p_value)


class ScoreTests(unittest.TestCase):
    def test_oe_loss_matches_the_hand_computed_values_from_the_temporal_tests(self):
        # Third frame repeats the first; adjacent frames differ. Same cases as tests/test_coralai_temporal.py.
        self.assertAlmostEqual(oe_loss(np.array([[1, 0], [0, 1], [1, 0]])), 1 / 3, places=9)
        self.assertAlmostEqual(oe_loss(np.tile([[1, 0]], (4, 1))), 0.75)           # unchanged world: (T-1)/T
        self.assertEqual(oe_loss(np.array([[1, 0], [-1, 0]])), 0.0)                # masked zeros floor negatives
        with self.assertRaises(ValueError):
            oe_loss(np.array([[1, 0]]))

    def test_other_scores_on_tiny_examples(self):
        frames = np.array([[1, 0], [0, 1], [1, 0]], dtype=float)
        self.assertAlmostEqual(first_last_similarity(frames), 1.0)
        self.assertAlmostEqual(mean_consecutive_similarity(frames), 0.0)
        self.assertAlmostEqual(mean_similarity_to_all_earlier(frames), (0.0 + 0.5) / 2)

    def test_spearman(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)


class ReliabilityTests(unittest.TestCase):
    def table(self, world_sd, noise_sd, seed_shift_sd=0.0, worlds=60, seeds=3, rng_seed=1):
        rng = np.random.default_rng(rng_seed)
        return (rng.normal(0, world_sd, (worlds, 1)) + rng.normal(0, seed_shift_sd, (1, seeds))
                + rng.normal(0, noise_sd, (worlds, seeds)))

    def test_clear_world_differences_give_high_reliability(self):
        result = reliability(self.table(world_sd=1.0, noise_sd=0.1))
        self.assertGreater(result["reliability"], 0.9)
        self.assertGreater(result["seed_pair_rank_r"], 0.8)

    def test_pure_noise_gives_low_reliability_and_a_large_p_value(self):
        table = self.table(world_sd=0.0, noise_sd=1.0)
        self.assertLess(reliability(table)["reliability"], 0.3)
        self.assertGreater(world_effect_p_value(table, draws=500), 0.05)

    def test_a_real_world_effect_is_detected_by_the_permutation_test(self):
        self.assertLess(world_effect_p_value(self.table(world_sd=1.0, noise_sd=0.5), draws=500), 0.01)

    def test_a_shift_shared_by_all_worlds_does_not_count_as_noise(self):
        plain = reliability(self.table(world_sd=1.0, noise_sd=0.3, seed_shift_sd=0.0))
        shifted = reliability(self.table(world_sd=1.0, noise_sd=0.3, seed_shift_sd=5.0))
        self.assertAlmostEqual(plain["reliability"], shifted["reliability"], delta=0.1)
        self.assertGreater(shifted["seed_effect_sd"], 1.0)

    def test_rejects_unusable_tables(self):
        for bad in (np.zeros((2, 3)), np.zeros((5, 1)), np.full((5, 3), np.nan)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                reliability(bad)

    def test_luck_only_gain_grows_with_more_worlds_to_pick_from(self):
        few = best_of_n_by_noise(1.0, 3, 3, draws=2000)["mean_gap"]
        many = best_of_n_by_noise(1.0, 50, 3, draws=2000)["mean_gap"]
        self.assertGreater(many, few)


class LoadRunsTests(unittest.TestCase):
    def build(self, root, stored_loss_offset=0.0):
        rng = np.random.default_rng(0)
        (root / "candidates").mkdir()
        (root / "search_settings.json").write_text(json.dumps({"search_seeds": [303, 7]}))
        (root / "candidates.csv").write_text("id,shift_interval,shift_cells\ng00_c00,10,2\ng00_c01,10,2\ng00_c02,20,3\n")
        for name in ("g00_c00", "g00_c01", "g00_c02"):
            for folder in (root / "candidates" / name, root / "candidates" / name / "seed_7"):
                folder.mkdir(parents=True, exist_ok=True)
                z = rng.normal(size=(4, 8))
                z /= np.linalg.norm(z, axis=1, keepdims=True)
                np.save(folder / "embeddings.npy", z)
                (folder / "scores.json").write_text(json.dumps({"loss_oe": oe_loss(z) + stored_loss_offset}))

    def test_duplicate_worlds_are_merged_and_scores_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build(root)
            keys, embeddings, seeds, validation = load_runs(root)
        self.assertEqual(keys, [(10, 2), (20, 3)])
        self.assertEqual(embeddings.shape, (2, 2, 4, 8))
        self.assertEqual(seeds, [303, 7])
        self.assertEqual(validation["runs_checked"], 6)

    def test_refuses_when_the_numpy_score_disagrees_with_the_stored_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build(root, stored_loss_offset=0.01)
            with self.assertRaises(ValueError):
                load_runs(root)


if __name__ == "__main__":
    unittest.main()
