"""Failure/resume and renderer regressions without simulations or inference."""
import ast
import copy
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import run_food_movement_batch as runner
from scripts.coralai_rendering import (GENOME_RGB, ROTATION_RGB, render_genome_rgb,
    render_rotation_rgb, renderer_metadata)
from scripts.food_movement_batch_common import (ROOT, build_condition_configs, load_protocol,
    make_run_config, save_json, validate_seeds, verify_run_directory)
from scripts.score_food_movement_followup_vision import main as score_main, _worker_clip, _worker_siglip
from scripts.analyze_food_movement_followup import load_cohort_time_averaged_diff
from scripts.analyze_rendering_sensitivity import analyze as analyze_rendering, load_execution
from scripts.food_movement_batch_common import sha256


class SafetyTests(unittest.TestCase):
    def test_analysis_validates_frozen_execution_without_requiring_current_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            protocol = {'source_sha256': {'scripts/score_rendering_sensitivity.py': 'archived-source'}}
            for name, data in (('protocol', protocol), ('mappings', {}), ('frames', [])):
                save_json(root/f'{name}.json', data)
            execution = {f'{name}_sha256': sha256(root/f'{name}.json') for name in ('protocol', 'mappings', 'frames')}
            execution['script_sha256'] = 'archived-source'
            save_json(root/'clip_execution.json', execution)
            self.assertEqual(load_execution(root, protocol, 'clip'), execution)
            save_json(root/'frames.json', ['changed'])
            with self.assertRaisesRegex(ValueError, 'Frozen frames'):
                load_execution(root, protocol, 'clip')

    def test_rendering_analysis_requires_fresh_external_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root/'evidence'; source.mkdir()
            marker = source/'scores.csv'; marker.write_text('original')
            with self.assertRaisesRegex(ValueError, 'outside scoring evidence'):
                analyze_rendering(source, source/'analysis')
            with self.assertRaises(FileExistsError):
                analyze_rendering(source, root)
            self.assertEqual(marker.read_text(), 'original')

    def test_invalid_seeds_and_condition_names_are_rejected(self):
        for seeds in ([], [1, 1], [-1], [2**32], [True], [1.5]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                validate_seeds(seeds)
        self.assertEqual(validate_seeds([0, 2**32-1]), [0, 2**32-1])
        for conditions in (['fixed', 'typo'], ['fixed', 'fixed']):
            with self.assertRaises(ValueError):
                build_condition_configs(load_protocol(), conditions=conditions)

    def test_resume_inherits_saved_cohort_and_preserves_initial_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            configs, resolved = build_condition_configs(load_protocol(), conditions=['fixed', 'faster'])
            seeds = [1106, 1107]
            plan = [{'run_id': f'{c}/seed_{s}', 'condition': c, 'seed': s}
                    for c in configs for s in seeds]
            provenance = {'simulator_provenance': {'source_sha256': {'physics.py': 'original'}},
                          'git_commit': 'old', 'git_dirty': True, 'relevant_dirty_files': []}
            manifest = {'resolved_parameters': resolved, 'conditions': list(configs), 'seeds': seeds,
                        'condition_configs': configs, 'planned_runs': plan, 'provenance': provenance,
                        'command': 'original command', 'created_at_utc': 'original time'}
            save_json(root / 'batch_manifest.json', manifest)
            (root / 'requirements-used.txt').write_text('original dependencies')
            (root / 'relevant_working_tree.patch').write_text('original patch')
            summary = {'total_planned': 4, 'completed_count': 4, 'failed_count': 0,
                       'incomplete_count': 0, 'remaining_count': 0, 'estimated_remaining_seconds': 0,
                       'runs': [{'run_id': p['run_id'], 'status': 'completed'} for p in plan]}
            with patch.object(runner, 'collect_provenance', return_value=copy.deepcopy(provenance)) as collect, \
                 patch.object(runner, 'preflight_configs', return_value={}), \
                 patch.object(runner, 'inspect_batch_progress', return_value=summary), \
                 patch.object(runner, 'execute_single_run') as execute:
                self.assertEqual(runner.main(['--output-dir', d, '--resume', '--skip-report']), 0)
                collect.assert_called_once()
                self.assertFalse(collect.call_args.kwargs['write_patch'])
                execute.assert_not_called()
                updated = json.loads((root / 'batch_manifest.json').read_text())
                self.assertEqual({k: updated[k] for k in manifest}, manifest)
                self.assertEqual(len(updated['resumptions']), 1)
                before = (root / 'batch_manifest.json').read_bytes()
                collect.return_value['simulator_provenance'] = {'changed': True}
                with self.assertRaisesRegex(ValueError, 'changed simulator'):
                    runner.main(['--output-dir', d, '--resume', '--skip-report'])
                self.assertEqual((root / 'batch_manifest.json').read_bytes(), before)
            self.assertEqual((root / 'requirements-used.txt').read_text(), 'original dependencies')
            self.assertEqual((root / 'relevant_working_tree.patch').read_text(), 'original patch')

    def test_corrupt_status_is_isolated_and_sparse_archive_names_are_safe(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); slot = root / 'runs/fixed/seed_1'; slot.mkdir(parents=True)
            (slot / 'run_status.json').write_text('{broken')
            plan = [{'condition': 'fixed', 'seed': 1}]
            with patch.object(runner, 'verify_run_directory', return_value=('missing', {})):
                result = runner.inspect_batch_progress(root, plan, {'fixed/seed_1': {}},
                                                       capture_interval=50, checkpoint_interval=50)
            self.assertEqual(result['incomplete_count'], 1)
            self.assertIn('Unreadable', result['runs'][0]['prior_error'])
            (slot / 'failed_attempts/attempt_002_incomplete').mkdir(parents=True)
            archived = runner.archive_failed_attempt(slot, 'incomplete')
            self.assertEqual(archived.name, 'attempt_003_incomplete')
            self.assertEqual((archived / 'run_status.json').read_text(), '{broken')

    def test_structurally_invalid_run_metadata_is_incomplete(self):
        configs, _ = build_condition_configs(load_protocol(), conditions=['fixed'])
        cfg = make_run_config(configs['fixed'], 1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for meta, config in (([], cfg), ({}, []), ({}, {'unknown': 1})):
                save_json(p / 'meta.json', meta); save_json(p / 'config.json', config)
                status, _ = verify_run_directory(p, cfg, capture_interval=50, checkpoint_interval=50)
                self.assertEqual(status, 'incomplete')

    def test_run_refusal_does_not_overwrite_input_config(self):
        with tempfile.TemporaryDirectory() as d:
            slot = Path(d); (slot / 'run').mkdir(); (slot / 'input_config.json').write_text('original')
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                runner.execute_single_run(slot, 'fixed/seed_1', {}, {}, capture_interval=50,
                    checkpoint_interval=50, timeout_seconds=1, provenance_meta={})
            self.assertEqual((slot / 'input_config.json').read_text(), 'original')

    def test_scoring_force_and_direct_workers_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / 'clip_per_frame.csv').write_text('original')
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                score_main(['--batch-dir', str(ROOT / 'results/week14/food_movement_batch'),
                            '--output-dir', d, '--force'])
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                _worker_clip({}, root, root)
            (root / 'siglip_metadata.json').write_text('original')
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                _worker_siglip({}, root, root, {})
            self.assertEqual((root / 'clip_per_frame.csv').read_text(), 'original')

    def test_wrong_model_protocol_is_rejected_before_output_creation(self):
        protocol = json.loads((ROOT / 'results/week14/food_movement_followup/protocol.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); path = root / 'protocol.json'; dest = root / 'scores'
            protocol['vision']['models']['siglip']['revision'] = 'different'
            save_json(path, protocol)
            with self.assertRaisesRegex(ValueError, 'identity/revision'):
                score_main(['--protocol', str(path), '--output-dir', str(dest), '--batch-dir', d])
            self.assertFalse(dest.exists())

    def test_time_average_rejects_duplicate_or_missing_completed_updates(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / 'report').mkdir()
            path = root / 'report/per_update_measurements.csv'
            def write(updates):
                with path.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['run_id', 'completed_update', 'occupied_cells'])
                    writer.writerows(['fixed/seed_1', u, u] for u in updates)
            write(range(0, 1001))
            self.assertEqual(load_cohort_time_averaged_diff(root), {'fixed/seed_1': 500.5})
            write([*range(0, 1000), 999])  # Same row count, but duplicate 999 and missing 1000.
            with self.assertRaisesRegex(ValueError, 'each completed update'):
                load_cohort_time_averaged_diff(root)

    def test_renderers_have_independent_channel_and_orientation_oracles(self):
        state = np.zeros((1, 14, 2, 3), dtype=np.float32)
        state[0, 0] = [[0, 1, 2], [3, 4, 5]]
        state[0, 1] = 2
        state[0, 12] = [[0, 1, 2], [3, 2, 1]]
        state[0, 13] = [[-1, 10, 20], [30, 20, 10]]
        rotation = np.asarray(render_rotation_rgb(state))
        self.assertEqual(rotation.shape, (3, 2, 3))
        np.testing.assert_array_equal(rotation[..., 2], [[0, 255], [85, 170], [170, 85]])
        np.testing.assert_array_equal(rotation[..., 1], np.full((3, 2), 255))
        # Extract the real screenshot functions without importing/running its CLI/Taichi.
        source = ROOT / 'external/coralai/experiments/coral_dev/headless_coral.py'
        functions = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)
                     and n.name in ('scalar_channel', 'make_frame')]
        namespace = {'np': np}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
        substrate = SimpleNamespace(mem=torch.from_numpy(state), w=2, h=3,
                                    windex={'energy': 0, 'infra': 1, 'genome': 13})
        np.testing.assert_array_equal(render_genome_rgb(state), namespace['make_frame'](substrate))
        self.assertFalse(np.array_equal(rotation, render_genome_rgb(state)))
        changed = state.copy(); changed[0, 13] *= 2
        np.testing.assert_array_equal(rotation, render_rotation_rgb(changed))
        changed = state.copy(); changed[0, 12] = np.roll(changed[0, 12], 1, axis=0)
        self.assertFalse(np.array_equal(rotation, render_rotation_rgb(changed)))
        for name, channel in ((ROTATION_RGB, 12), (GENOME_RGB, 13)):
            metadata = renderer_metadata(name, (2, 3))
            self.assertEqual(metadata['channels_rgb'], [0, 1, channel])
            self.assertEqual(metadata['source_dimensions_wh'], [2, 3])


if __name__ == '__main__':
    unittest.main()
