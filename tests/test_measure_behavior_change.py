"""Tests for the issue #47 direct change measurements (numpy only; no simulation needed)."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.measure_behavior_change import (analyze_batch, churn_metrics, exact_sign_flip_p, paired_comparison,
                                             read_cell_events, snapshot_metrics)

HEADER = ["completed_update", "occupied_before", "occupied_after", "net_gains", "net_losses", "colonization_gains",
          "colonization_losses", "colonization_replacements", "cull_replacements"]


def write_events(path, gains, losses, replacements=None, occupied=100):
    """Occupancy stays put when gains == losses; otherwise it follows the bookkeeping."""
    path.parent.mkdir(parents=True, exist_ok=True)
    replacements = replacements or [0] * len(gains)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for index, (g, l, r) in enumerate(zip(gains, losses, replacements), start=1):
            writer.writerow([index, occupied, occupied + g - l, g, l, g, l, r, 0])
            occupied += g - l


class MeasureTests(unittest.TestCase):
    def events(self, gains, losses, replacements=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cell_events.csv"
            write_events(path, gains, losses, replacements)
            return read_cell_events(path)

    def test_a_static_world_has_zero_churn(self):
        metrics = churn_metrics(self.events([0] * 20, [0] * 20))
        self.assertEqual(metrics["early_churn_rate"], 0)
        self.assertEqual(metrics["late_churn_rate"], 0)
        self.assertIsNone(metrics["late_over_early"])        # undefined, never silently 0 or inf

    def test_churn_rate_is_changes_per_occupied_cell(self):
        metrics = churn_metrics(self.events([5] * 20, [5] * 20))   # 10 changes on 100 cells every update
        self.assertAlmostEqual(metrics["late_churn_rate"], 0.10)
        self.assertAlmostEqual(metrics["late_over_early"], 1.0)

    def test_a_world_that_settles_has_a_small_late_over_early_ratio(self):
        gains = [8] * 10 + [1] * 10
        metrics = churn_metrics(self.events(gains, gains))
        self.assertAlmostEqual(metrics["late_over_early"], 1 / 8)

    def test_replacements_are_counted_separately_from_gains_and_losses(self):
        metrics = churn_metrics(self.events([0] * 8, [0] * 8, replacements=[0] * 4 + [10] * 4))
        self.assertEqual(metrics["late_churn_rate"], 0)
        self.assertAlmostEqual(metrics["late_replacement_rate"], 0.10)

    def test_inconsistent_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cell_events.csv"
            write_events(path, [3] * 6, [3] * 6)
            lines = path.read_text().splitlines()
            fields = lines[2].split(",")
            fields[2] = "999"                                  # occupied_after no longer matches the gains/losses
            lines[2] = ",".join(fields)
            path.write_text("\n".join(lines) + "\n")
            with self.assertRaises(ValueError):
                read_cell_events(path)
            write_events(path, [3] * 6, [3] * 6)
            fields = path.read_text().splitlines()
            del fields[3]                                      # a missing update
            path.write_text("\n".join(fields) + "\n")
            with self.assertRaises(ValueError):
                read_cell_events(path)


class StatisticsTests(unittest.TestCase):
    def test_exact_sign_flip_p_values(self):
        self.assertAlmostEqual(exact_sign_flip_p([1, 1, 1, 1, 1]), 2 / 32)      # smallest possible with 5 pairs
        self.assertAlmostEqual(exact_sign_flip_p([1, -1, 1, -1]), 1.0)
        with self.assertRaises(ValueError):
            exact_sign_flip_p([1.0])

    def test_pairs_match_on_seed_and_report_the_noise_floor(self):
        values = {("fixed", s): 1.0 + 0.1 * s for s in range(1, 6)}
        values.update({("faster", s): 1.0 + 0.1 * s + 0.5 for s in range(1, 6)})
        result = paired_comparison(values, "faster")
        self.assertEqual((result["positive"], result["negative"], result["n_pairs"]), (5, 0, 5))
        self.assertAlmostEqual(result["mean_difference"], 0.5)
        self.assertAlmostEqual(result["noise_floor_sd"], float(np.std([1.1, 1.2, 1.3, 1.4, 1.5], ddof=1)))
        self.assertGreater(result["difference_over_noise_floor"], 3)
        self.assertIsNone(paired_comparison({("fixed", 1): 1.0}, "faster"))


class BatchTests(unittest.TestCase):
    def build(self, root, faster_extra=0, snapshots=False):
        root.mkdir(parents=True, exist_ok=True)
        planned = []
        for condition in ("fixed", "faster"):
            for seed in (1, 2, 3, 4, 5):
                planned.append({"run_id": f"{condition}/seed_{seed}", "condition": condition, "seed": seed})
                churn = 4 + seed % 2 + (faster_extra if condition == "faster" else 0)
                run = root / "runs" / condition / f"seed_{seed}" / "run"
                write_events(run / "cell_events.csv", [churn] * 20, [churn] * 20)
                if snapshots:
                    (run / "frame_states").mkdir(parents=True)
                    for update in range(0, 200, 50):
                        state = np.full((1, 14, 6, 6), -1.0)
                        state[0, 13, 0, (update // 50) % 6] = 3.0     # one occupied cell that moves each snapshot
                        np.savez(run / "frame_states" / f"update_{update:07d}.npz", state=state, completed_update=update)
        (root / "batch_manifest.json").write_text(json.dumps({"planned_runs": planned}))

    def test_a_real_difference_is_found_and_matches_the_hand_computation(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.build(Path(tmp), faster_extra=3)
            result, _ = analyze_batch(tmp, include_snapshots=False)
        primary = [r for r in result["paired"] if r["primary"]][0]
        self.assertEqual((primary["positive"], primary["negative"]), (5, 0))
        self.assertAlmostEqual(primary["mean_difference"], 0.06)                # (2*7)/100 - (2*4)/100
        self.assertAlmostEqual(primary["exact_sign_flip_p"], 2 / 32)
        self.assertEqual(result["missing_or_skipped"], [])

    def test_identical_conditions_show_no_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.build(Path(tmp), faster_extra=0)
            result, _ = analyze_batch(tmp, include_snapshots=False)
        primary = [r for r in result["paired"] if r["primary"]][0]
        self.assertEqual(primary["mean_difference"], 0)
        self.assertEqual(primary["zero"], 5)
        self.assertEqual(primary["exact_sign_flip_p"], 1.0)

    def test_missing_runs_are_reported_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.build(Path(tmp))
            (Path(tmp) / "runs" / "faster" / "seed_5" / "run" / "cell_events.csv").unlink()
            result, _ = analyze_batch(tmp, include_snapshots=False)
        self.assertEqual([m["run_id"] for m in result["missing_or_skipped"]], ["faster/seed_5"])
        self.assertEqual([r for r in result["paired"] if r["primary"]][0]["n_pairs"], 4)

    def test_snapshot_change_is_measured_from_saved_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.build(Path(tmp), snapshots=True)
            metrics = snapshot_metrics(Path(tmp) / "runs" / "fixed" / "seed_1" / "run")
            result, _ = analyze_batch(tmp, include_snapshots=True)
        self.assertEqual(metrics["snapshots"], 4)
        self.assertAlmostEqual(metrics["snapshot_late_change"], 2 / 36)         # one cell vacated, one occupied, per step
        self.assertTrue(all("snapshot_late_change" in row for row in result["per_run"]))


if __name__ == "__main__":
    unittest.main()
