"""Rendering-only fixtures; no simulator launches or model downloads."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.compare_trail_reference import gui_values, headless_image, rgb_image
from scripts.score_rendering_sensitivity import (load_array, prepare, relabel, render,
    scoring_image, verify_images)


class RenderingSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((1,14,2,2),dtype=np.float32)
        self.state[0,0] = [[0,1],[2,3]]
        self.state[0,1] = [[4,3],[2,1]]
        self.state[0,12] = [[3,1],[0,2]]
        self.state[0,13] = [[-1,10],[20,30]]
        self.mapping = {'ids':[10,20,30],'targets':[30,10,20]}

    def test_baselines_match_independent_existing_renderers(self):
        state = torch.from_numpy(self.state.copy())
        np.testing.assert_array_equal(render(self.state),headless_image(state))
        np.testing.assert_array_equal(render(self.state,historical=True),rgb_image(gui_values(state)))
        self.assertFalse(np.array_equal(render(self.state),render(self.state,historical=True)))

    def test_permutation_changes_only_genome_display_with_known_pixel_oracle(self):
        before = self.state.copy()
        baseline = np.asarray(render(self.state))
        changed = np.asarray(render(self.state,self.mapping))
        np.testing.assert_array_equal(changed[...,2],np.array([[0,90],[255,172]],dtype=np.uint8))
        np.testing.assert_array_equal(changed[...,:2],baseline[...,:2])
        np.testing.assert_array_equal(changed[0,0],baseline[0,0])
        np.testing.assert_array_equal(self.state,before)
        np.testing.assert_array_equal(np.asarray(scoring_image(Image.fromarray(changed)))[...,:2],
                                      np.asarray(scoring_image(Image.fromarray(baseline)))[...,:2])

    def test_group_mapping_reused_across_snapshots_and_preserves_negative_ids(self):
        a = np.array([[-1,10,20],[-7,30,10]],dtype=np.float32)
        b = np.array([[30,20,10]],dtype=np.float32)
        np.testing.assert_array_equal(relabel(a,self.mapping),[[-1,30,10],[-7,20,30]])
        np.testing.assert_array_equal(relabel(b,self.mapping),[[20,10,30]])
        np.testing.assert_array_equal(a,[[-1,10,20],[-7,30,10]])
        with self.assertRaisesRegex(ValueError,'Unmapped'):
            relabel(np.array([11],dtype=np.float32),self.mapping)

    def test_historical_pipeline_is_invariant_to_genome_display_mapping(self):
        np.testing.assert_array_equal(render(self.state,historical=True),
                                      render(self.state,self.mapping,historical=True))
        edited = self.state.copy(); edited[0,13] = relabel(edited[0,13],self.mapping)
        np.testing.assert_array_equal(render(self.state,historical=True),render(edited,historical=True))

    def test_source_files_and_read_only_arrays_are_protected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); path=root/'state.npz'; png=root/'screenshot.png'
            state=np.zeros((1,14,400,400),dtype=np.float32); state[0,13]=-1
            state[0,13,3,5]=10; state[0,13,4,6]=20; state[0,13,5,7]=30
            np.savez_compressed(path,state=state,completed_update=50)
            render(state).save(png)
            hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,png)]
            loaded=load_array(path,50)
            self.assertFalse(loaded.flags.writeable)
            images={'screenshot_baseline':render(loaded),'permutation_0':render(loaded,self.mapping)}
            verify_images(loaded,images,png)
            self.assertEqual(hashes,[hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,png)])
            with self.assertRaisesRegex(ValueError,'pixel mismatch'):
                verify_images(loaded,{'screenshot_baseline':Image.new('RGB',(400,400))},png)

    def test_existing_output_is_refused_before_scoring(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError): prepare(Path(d))


if __name__ == '__main__': unittest.main()
