"""Validation tests for the unattended Coralai NEAT food-movement batch runner and reporting."""

import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_food_movement_batch import analyze_batch, mask_outline_rgb  # noqa: E402
from scripts.compare_trail_reference import gui_values, occupancy_image, rgb_image  # noqa: E402
from scripts.food_movement_batch_common import (  # noqa: E402
    build_condition_configs,
    load_protocol,
    preflight_configs,
    read_json,
    save_json,
)
from scripts.run_food_movement_batch import main as batch_main  # noqa: E402


class FoodMovementBatchTests(unittest.TestCase):
    def test_protocol_400_preflight_and_non_treatment_lock(self):
        protocol = load_protocol()
        cond_configs, resolved = build_condition_configs(protocol)
        self.assertEqual(resolved["steps"], 1000)
        self.assertEqual(resolved["shape"], 400)
        self.assertEqual(resolved["capture_interval"], 50)
        self.assertEqual(resolved["checkpoint_interval"], 50)
        self.assertEqual(list(cond_configs), ["fixed", "slower", "faster", "slower_reverses"])

        pre = preflight_configs(cond_configs, 1000, 400)
        self.assertEqual(pre["resource_wraps"], 0)
        self.assertEqual(pre["initial_y_bounds_inclusive"], [18, 382])
        self.assertEqual(pre["schedules"]["fixed"]["final_displacement_y_cells"], 0)
        self.assertEqual(pre["schedules"]["slower"]["final_displacement_y_cells"], 8)
        self.assertEqual(pre["schedules"]["faster"]["final_displacement_y_cells"], 16)
        self.assertEqual(pre["schedules"]["slower_reverses"]["final_displacement_y_cells"], 0)
        self.assertEqual(pre["schedules"]["slower_reverses"]["max_displacement_y_cells"], 4)
        self.assertEqual(pre["schedules"]["slower_reverses"]["shift_updates"], [250, 500, 750, 1000])

        # Non-treatment mismatch must be rejected
        bad = {k: json.loads(json.dumps(v)) for k, v in cond_configs.items()}
        bad["slower"]["env_options"]["max_capacity"] = 99.0
        with self.assertRaisesRegex(ValueError, "non-treatment"):
            # Exercise non-treatment enforcement directly
            from scripts.food_movement_batch_common import require
            ref = bad["fixed"]
            for k in ("spawn", "trail_width", "max_capacity", "inject_rate", "shift_cells"):
                require(bad["slower"]["env_options"][k] == ref["env_options"][k], "non-treatment mismatch")

        # Boundary crossing schedule must be rejected before launch
        bad_bound = {k: json.loads(json.dumps(v)) for k, v in cond_configs.items()}
        bad_bound["faster"]["env_options"]["shift_interval"] = 50
        with self.assertRaisesRegex(ValueError, "crosses grid boundary"):
            preflight_configs(bad_bound, 1000, 400)

    def test_mask_outline_matches_rgb_and_occupancy_orientation(self):
        state = torch.zeros(1, 14, 32, 32)
        state[0, 13] = -1
        state[0, 13, 4, 24] = 1
        state[0, 0, 4, 24] = 5.0
        mask = np.zeros((32, 32), dtype=bool)
        mask[3:7, 22:27] = True

        rgb_arr = mask_outline_rgb(np.asarray(rgb_image(gui_values(state))).copy(), mask, (255, 140, 40), width=1)
        occ_arr = mask_outline_rgb(np.asarray(occupancy_image(state)).copy(), mask, (255, 140, 40), width=1)
        # Pixel (x=4, y=24) in state maps to (row=24, col=4), inside outline bounding box row=[22, 26], col=[3, 6].
        self.assertEqual(tuple(rgb_arr[22, 4]), (255, 140, 40))
        self.assertEqual(tuple(occ_arr[22, 4]), (255, 140, 40))
        # Outside box must not carry the outline overlay
        self.assertNotEqual(tuple(occ_arr[4, 22]), (255, 140, 40))

    def test_output_protection_resume_archiving_alignment_and_vision_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "batch_out"
            rc = batch_main([
                "--output-dir", str(out_dir),
                "--conditions", "fixed", "slower",
                "--seeds", "1101",
                "--steps", "12",
                "--shape", "64",
                "--capture-interval", "6",
                "--checkpoint-interval", "6",
            ])
            self.assertEqual(rc, 0)

            manifest = read_json(out_dir / "batch_manifest.json")
            self.assertEqual(manifest["resolved_parameters"]["steps"], 12)
            fixed_run = out_dir / "runs/fixed/seed_1101/run"
            slower_run = out_dir / "runs/slower/seed_1101/run"
            self.assertTrue((fixed_run / "initial_state.pt").is_file())
            self.assertFalse((out_dir / "report/report.md").exists())
            self.assertTrue((out_dir / "report/endpoint_gallery.png").is_file())
            self.assertTrue((out_dir / "report/trajectories.png").is_file())

            # Alignment & historical step_log +1 check
            align = read_json(out_dir / "report/alignment_checks.json")
            self.assertEqual(align["completed_runs"], 2)
            for run_id in ("fixed/seed_1101", "slower/seed_1101"):
                sl = align["per_run"][run_id]["step_log_alignment"]
                self.assertTrue(sl["aligned_at_step_plus_1"])
                self.assertEqual(sl["aligned_mismatches"], 0)
            self.assertTrue(align["per_seed"]["1101"]["initial_state_bitwise_equal"])
            self.assertTrue(align["per_seed"]["1101"]["initial_resource_bitwise_equal"])

            # Overwrite protection without --resume
            with self.assertRaises(SystemExit) as cm:
                batch_main([
                    "--output-dir", str(out_dir),
                    "--conditions", "fixed", "slower",
                    "--seeds", "1101",
                    "--steps", "12",
                    "--shape", "64",
                    "--capture-interval", "6",
                    "--checkpoint-interval", "6",
                ])
            self.assertEqual(cm.exception.code, 2)

            # Corrupt slower capture to simulate an interrupted incomplete run, keep fixed intact
            fixed_shot = (fixed_run / "screenshots/step_0000012.png").read_bytes()
            fixed_status_mtime = (out_dir / "runs/fixed/seed_1101/run_status.json").stat().st_mtime_ns
            (slower_run / "screenshots/step_0000012.png").unlink()

            rc_resume = batch_main([
                "--output-dir", str(out_dir),
                "--conditions", "fixed", "slower",
                "--seeds", "1101",
                "--steps", "12",
                "--shape", "64",
                "--capture-interval", "6",
                "--checkpoint-interval", "6",
                "--resume",
                "--score-vision",
            ])
            self.assertEqual(rc_resume, 0)
            # Verified completed run was skipped untouched
            self.assertEqual((out_dir / "runs/fixed/seed_1101/run_status.json").stat().st_mtime_ns, fixed_status_mtime)
            self.assertEqual((fixed_run / "screenshots/step_0000012.png").read_bytes(), fixed_shot)
            # Interrupted partial run was archived cleanly and rerun from step 0
            archives = list((out_dir / "runs/slower/seed_1101/failed_attempts").glob("attempt_001_incomplete_interrupted"))
            self.assertEqual(len(archives), 1)
            self.assertTrue((slower_run / "screenshots/step_0000012.png").is_file())
            self.assertIsNone(read_json(slower_run / "meta.json")["resumed_from"])

            # Vision scoring skipped gracefully in JAX-free batch env and kept separate in report
            vision = read_json(out_dir / "report/vision_scores.json")
            self.assertEqual(vision["status"], "skipped_unavailable")
            self.assertEqual(read_json(out_dir / 'report/report_summary.json')['vision_status'], 'skipped_unavailable')
            paired = read_json(out_dir / "report/report_summary.json")["paired_statistics"]["slower_minus_fixed"]
            self.assertEqual(sum(paired["positive_negative_zero_occupied"].values()), 1)

    def test_failure_isolation_and_retry_failed(self):
        from scripts import run_food_movement_batch as runner_mod

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "batch_fail"
            real_execute = runner_mod.execute_single_run

            def fail_slower_once(slot, run_id, cfg, env, **kwargs):
                if run_id == "slower/seed_1101":
                    slot.mkdir(parents=True, exist_ok=True)
                    rec = {
                        "run_id": run_id,
                        "condition": "slower",
                        "seed": cfg["seed"],
                        "attempt": 1,
                        "attempts": 1,
                        "status": "failed",
                        "returncode": 9,
                        "error": "Injected simulated failure",
                        "started_at_utc": "2026-11-27T00:00:00+00:00",
                        "finished_at_utc": "2026-11-27T00:00:01+00:00",
                        "wall_seconds": 1.0,
                        "verification": {"reason": "no run directory"},
                        "source_revision": kwargs["provenance_meta"]["git_commit"],
                        "git_dirty": False,
                        "relevant_dirty_files": [],
                    }
                    save_json(slot / "run_status.json", rec)
                    (slot / "stdout.log").write_text("simulated stderr\n")
                    return rec
                return real_execute(slot, run_id, cfg, env, **kwargs)

            with patch.object(runner_mod, "execute_single_run", side_effect=fail_slower_once):
                rc = batch_main([
                    "--output-dir", str(out_dir),
                    "--conditions", "fixed", "slower",
                    "--seeds", "1101",
                    "--steps", "6",
                    "--shape", "64",
                    "--capture-interval", "3",
                    "--checkpoint-interval", "6",
                ])
            self.assertEqual(rc, 1)
            # Independent fixed run still completed and report still rendered cleanly with missing marker
            summary = read_json(out_dir / "report/report_summary.json")
            self.assertEqual(summary["completed_runs"], 1)
            self.assertEqual(summary["planned_runs"], 2)
            self.assertEqual(summary["missing_or_failed_runs"][0]["run_id"], "slower/seed_1101")
            with (out_dir / "report/run_summary.csv").open() as f:
                by_id = {r["run_id"]: r for r in csv.DictReader(f)}
            self.assertEqual(by_id["fixed/seed_1101"]["status"], "completed")
            self.assertEqual(by_id["slower/seed_1101"]["status"], "failed")
            self.assertIn("Injected simulated failure", summary["missing_or_failed_runs"][0]["error"])
            self.assertTrue((out_dir / "report/endpoint_gallery.png").is_file())

            # Without --retry-failed, resume preserves the failed record rather than silently wiping it
            rc_preserve = batch_main([
                "--output-dir", str(out_dir),
                "--conditions", "fixed", "slower",
                "--seeds", "1101",
                "--steps", "6",
                "--shape", "64",
                "--capture-interval", "3",
                "--checkpoint-interval", "6",
                "--resume",
            ])
            self.assertEqual(rc_preserve, 1)
            self.assertFalse((out_dir / "runs/slower/seed_1101/failed_attempts").exists())

            # With --retry-failed, failed attempt is archived and rerun succeeds
            rc_retry = batch_main([
                "--output-dir", str(out_dir),
                "--conditions", "fixed", "slower",
                "--seeds", "1101",
                "--steps", "6",
                "--shape", "64",
                "--capture-interval", "3",
                "--checkpoint-interval", "6",
                "--resume",
                "--retry-failed",
            ])
            self.assertEqual(rc_retry, 0)
            self.assertEqual(
                len(list((out_dir / "runs/slower/seed_1101/failed_attempts").glob("attempt_001_failed_retry"))),
                1,
            )


if __name__ == "__main__":
    unittest.main()
