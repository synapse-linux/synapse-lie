# SPDX-License-Identifier: MIT
"""Check the actual retained selected caller, never a fabricated model body."""
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('model_compose',
    Path(__file__).with_name('q8-generic-cu-model-compose.py'))
MODEL=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODEL)
PARENT=(ROOT/'evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/'
    'lie-q8-cu-normal-build-20261105-r757/workspace/canonical-executor.cpp')


class Composition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=PARENT.read_bytes()

    def test_actual_parent_and_exact_inverse(self):
        out,proof=MODEL.compose(self.raw)
        self.assertTrue(proof['inverse_exact'])
        self.assertFalse(proof['normal_model_promoted'])
        for before,after in reversed(MODEL.EDITS):
            out=out.replace(after.encode(),before.encode())
        self.assertEqual(out,self.raw)

    def test_every_missing_anchor_refused(self):
        for before,_ in MODEL.EDITS:
            with self.subTest(anchor=before):
                with self.assertRaises(ValueError):
                    MODEL.compose(self.raw.replace(before.encode(),b'/* missing */'))

    def test_every_duplicate_anchor_refused(self):
        for before,_ in MODEL.EDITS:
            with self.subTest(anchor=before):
                with self.assertRaises(ValueError):
                    MODEL.compose(self.raw+before.encode())

    def test_repeated_or_partial_composition_refused(self):
        out,_=MODEL.compose(self.raw)
        with self.assertRaises(ValueError):MODEL.compose(out)
        for before,after in MODEL.EDITS:
            with self.subTest(anchor=before):
                with self.assertRaises(ValueError):
                    MODEL.compose(self.raw.replace(before.encode(),after.encode()))

    def test_shared_c17_capture_and_no_normal_recipe_change(self):
        source=(ROOT/'src/models/qwen_q8_generic_cu_submit.c').read_text()
        self.assertIn('lie_gpu_graphs_current_body_route(stream)',source)
        self.assertNotIn('hipStream',source)
        self.assertEqual(source.count('lie_hip_qwen_q8_generic_cu_resident();'),1)
        self.assertIn('route==LIE_GPU_GRAPH_BODY_EAGER)call_once',source)
        self.assertNotIn('q8-generic-cu-model-compose.py',
            (ROOT/'cmake/provider/Source.cmake').read_text())
        adapter=(ROOT/'adapters/gufo_matrix_plan.hpp').read_text()
        self.assertIn('lie_qwen_matrix_observer_bind_generic_cu(&observer,error)',adapter)
        self.assertIn('#if defined(LIE_QWEN_Q8_GENERIC_CU_MODEL_SCREEN)',adapter)


if __name__=='__main__':unittest.main()
