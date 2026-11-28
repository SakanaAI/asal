"""Unit tests for the follow-up vision scoring and comparative analysis pipeline."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_food_movement_batch import analyze_batch  # noqa: E402
from scripts.analyze_food_movement_followup import (  # noqa: E402
    compute_rank_agreements,
    sign_counts,
    tree_digest,
)
from scripts.run_food_movement_batch import main as batch_main  # noqa: E402
from scripts.score_food_movement_followup_vision import (  # noqa: E402
    pearson_r,
    prepare_rendered_frames,
    spearman_rho,
)


class FollowupTests(unittest.TestCase):
    def test_correlations_and_sign_counts(self):
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
        self.assertAlmostEqual(spearman_rho([1, 1, 2], [10, 10, 20]), 1.0)
        self.assertIsNone(spearman_rho([5, 5, 5], [1, 2, 3]))
        self.assertAlmostEqual(pearson_r([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertEqual(sign_counts([5, -2, 0, 1]), {"positive": 2, "negative": 1, "zero": 1})

    def test_new_batch_report_splits_occupied_and_same_mask_sign_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tiny_batch"
            rc = batch_main([
                "--output-dir", str(out_dir),
                "--conditions", "fixed", "faster",
                "--seeds", "1101",
                "--steps", "6",
                "--shape", "64",
                "--capture-interval", "3",
                "--checkpoint-interval", "6",
            ])
            self.assertEqual(rc, 0)
            self.assertFalse((out_dir / "report/report.md").exists())
            summary = json.loads((out_dir / "report/report_summary.json").read_text())
            self.assertIn("positive_negative_zero_occupied", summary["paired_statistics"]["faster_minus_fixed"])
            self.assertIn("positive_negative_zero_same_mask", summary["paired_statistics"]["faster_minus_fixed"])

    def test_vision_preparation_rejects_mismatched_protocol_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "batch"
            rc = batch_main([
                "--output-dir", str(out_dir),
                "--conditions", "fixed", "faster",
                "--seeds", "1106",
                "--steps", "6",
                "--shape", "64",
                "--capture-interval", "3",
                "--checkpoint-interval", "6",
            ])
            self.assertEqual(rc, 0)
            protocol = json.loads((ROOT / "results/week14/food_movement_followup/protocol.json").read_text())
            with self.assertRaisesRegex(ValueError, "resolved_parameters"):
                prepare_rendered_frames(out_dir, protocol, tmp_dir / "frames")

    def test_rank_agreements_keeps_clip_and_siglip_separate(self):
        orig = {
            "runs": [
                {
                    "cohort": "exploratory", "condition": "fixed", "seed": 1101,
                    "endpoint_occupied": 100, "mean_occupied_1_1000": 90,
                    "endpoint_inside_source": 30, "endpoint_genome_shannon_bits": 3.0,
                    "clip_mean20": 0.25, "clip_endpoint_1000": 0.26,
                    "siglip_mean20": -10.0, "siglip_endpoint_1000": -9.8,
                },
                {
                    "cohort": "exploratory", "condition": "faster", "seed": 1101,
                    "endpoint_occupied": 150, "mean_occupied_1_1000": 120,
                    "endpoint_inside_source": 40, "endpoint_genome_shannon_bits": 2.5,
                    "clip_mean20": 0.24, "clip_endpoint_1000": 0.24,
                    "siglip_mean20": -8.0, "siglip_endpoint_1000": -7.9,
                },
            ],
            "paired": [
                {
                    "cohort": "exploratory", "treatment": "faster", "reference": "fixed", "seed": 1101,
                    "occupied_diff_endpoint": 50, "time_avg_occupied_1_1000_diff": 30,
                    "same_mask_inside_diff_endpoint": 20, "genome_entropy_diff_endpoint": -0.5,
                    "clip_mean20_diff": -0.01, "clip_endpoint_diff": -0.02,
                    "siglip_mean20_diff": 2.0, "siglip_endpoint_diff": 1.9,
                },
            ],
        }
        rows = compute_rank_agreements(orig, None)
        clip_occ = next(r for r in rows if r["scope"] == "run_level_exploratory_n20" and r["model"] == "CLIP" and r["vision_metric"] == "clip_mean20" and r["ecosystem_metric"] == "endpoint_occupied")
        sig_occ = next(r for r in rows if r["scope"] == "run_level_exploratory_n20" and r["model"] == "SigLIP" and r["vision_metric"] == "siglip_mean20" and r["ecosystem_metric"] == "endpoint_occupied")
        self.assertAlmostEqual(clip_occ["spearman_rho"], -1.0)
        self.assertAlmostEqual(sig_occ["spearman_rho"], 1.0)

    def test_tree_digest_detects_any_modification(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "a.txt").write_text("hello")
            first = tree_digest(d)
            (d / "a.txt").write_text("world")
            second = tree_digest(d)
            self.assertNotEqual(first["sha256"], second["sha256"])


if __name__ == "__main__":
    unittest.main()
