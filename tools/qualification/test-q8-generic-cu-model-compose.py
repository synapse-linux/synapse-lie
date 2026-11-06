# SPDX-License-Identifier: MIT
"""Check the actual retained selected caller, never a fabricated model body."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('model_compose',
    Path(__file__).with_name('q8-generic-cu-model-compose.py'))
MODEL=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODEL)
PARENT=(ROOT/'evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/'
    'lie-q8-cu-normal-build-20261105-r757/workspace/canonical-executor.cpp')
PARENT_HEADER=(PARENT.parent/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp')


class Composition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=PARENT.read_bytes()
        cls.header=PARENT_HEADER.read_bytes()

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

    def test_private_header_inverse_and_default_exclusions(self):
        out,proof=MODEL.compose_header(self.header)
        self.assertTrue(proof['inverse_exact'])
        self.assertFalse(proof['default_ordinary_decode'])
        self.assertFalse(proof['public_model_ABI_changed'])
        self.assertTrue(proof['legacy_helper_declarations_preserved'])
        self.assertTrue(proof['legacy_helper_wrappers_default_false'])
        for before,_ in MODEL.HEADER_EDITS:
            self.assertIn(before.encode(),out)
        for before,after in reversed(MODEL.HEADER_EDITS):
            out=out.replace(after.encode(),before.encode())
        self.assertEqual(out,self.header)

    def test_missing_duplicate_and_repeated_headers_refused(self):
        for before,after in MODEL.HEADER_EDITS:
            for raw in (self.header.replace(before.encode(),b'/*missing*/'),
                        self.header+before.encode(),
                        self.header.replace(before.encode(),after.encode())):
                with self.subTest(anchor=before):
                    with self.assertRaises(ValueError):MODEL.compose_header(raw)
        out,_=MODEL.compose_header(self.header)
        with self.assertRaises(ValueError):MODEL.compose_header(out)

    def test_all_actual_role_callers_forward_existing_semantics(self):
        out,proof=MODEL.compose(self.raw)
        source=out.decode()
        for anchor in (
            'Dense(l.indexer_k, x, s_.ik, n_tokens, error_msg, ordinary_input_decode)',
            'Dense(l.indexer_q, x, s_.iq, n_tokens, error_msg, ordinary_input_decode)',
            'MoeShared(l, x, n_tokens, error_msg, ordinary_decode)',
            'MoePrepare(l, x, n_tokens, error_msg, false, false, false, ordinary_decode)',
            'error_msg, ordinary_decode)) {',
            'ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase))'):
            self.assertIn(anchor,source)
        self.assertEqual(proof['ordinary_AR_semantics_forwarded_to'],
                         ['indexer.k','indexer.q','shared.down'])
        self.assertTrue(proof['private_executor_header_composition_required'])
        # Existing default-false speculative/catch-up callers are not patched.
        for anchor in ('MoeShared(l, base.mixed, rows, error_msg)',
                       'MoePrepare(l, s_.mixed, 1, error_msg, router_ready, shared_ready, topk_ready)'):
            self.assertIn(anchor,self.raw.decode())
            self.assertIn(anchor,source)

    def test_actual_CLI_requires_and_emits_matching_header(self):
        with tempfile.TemporaryDirectory(prefix='q8-caller-composition-') as tmp:
            dest=Path(tmp)/'composed'
            child=subprocess.run([sys.executable,'-B',str(SPEC.origin),
                str(PARENT),str(PARENT_HEADER),str(dest)],capture_output=True,timeout=10)
            self.assertEqual(child.returncode,0,child.stderr)
            self.assertEqual((dest/'executor.cpp').read_bytes(),MODEL.compose(self.raw)[0])
            self.assertEqual((dest/'executor.hpp').read_bytes(),MODEL.compose_header(self.header)[0])
            self.assertTrue((dest/'header-composition.json').is_file())

    def test_legacy_helper_overloads_delegate_without_numeric_duplication(self):
        out,proof=MODEL.compose(self.raw)
        source=out.decode()
        self.assertTrue(proof['legacy_helper_signatures_preserved'])
        self.assertFalse(proof['numerical_bodies_duplicated'])
        for name in ('Moe','MoePrepare','MoeShared'):
            self.assertEqual(source.count('bool Executor::'+name+'('),2)
        for call in (
            'return Moe(l, x, out, n_tokens, error_msg, last_only, iq2_scope, false);',
            'return MoePrepare(l, x, n_tokens, error_msg, router_ready, shared_ready, topk_ready, false);',
            'return MoeShared(l, x, n_tokens, error_msg, false);'):
            self.assertEqual(source.count(call),1)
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
