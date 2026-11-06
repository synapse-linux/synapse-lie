# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
import unittest

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('q2_feature64', Q / 'q2-feature64-compose.py')
compose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compose)
CANONICAL = (Q.parents[1] / 'kernels/hip/qwen_flash/routed.hpp').read_bytes()


class Feature64(unittest.TestCase):
    def test_reversible_body(self):
        result, proof = compose.compose(CANONICAL)
        self.assertTrue(proof['reverse_exact'])
        text = result.decode()
        for before, after in reversed(compose.EDITS):
            text = text.replace(after, before, 1)
        self.assertEqual(text.encode(), CANONICAL)
        self.assertIn('kWaveRowTiles = 1;', result.decode())
        self.assertEqual(proof['activation_fetch_slots'], 3)
        self.assertFalse(proof['device_numerics_or_timing'])

    def test_changed_geometry_anchor_refused(self):
        for before, _ in compose.EDITS:
            # Locate only the changed target body; other original templates
            # legitimately contain some of the same constants.
            text = CANONICAL.decode()
            start = text.index(compose.BEGIN)
            end = text.index(compose.END, start)
            changed = text[:start] + text[start:end].replace(before, before[:-1] + '@', 1) + text[end:]
            with self.subTest(anchor=before):
                with self.assertRaises(ValueError):
                    compose.compose(changed.encode())

    def test_complete_fixture_preserves_oracles_and_arm_plans(self):
        text = compose.fixture((Q / 'q2-wave-gpu.cpp').read_bytes()).decode()
        for token in ['q2_full_array_proof', 'Expected exactly two captured kernels',
                      'Captured borrowed argument differs', 'dependency_binding',
                      'cases==33&&graphs==3&&refusals==112&&timings==16',
                      'get(dw,hw.size())==hw', 'RoutedQ2Feature64Kernel',
                      'lie_qualify_q2_feature64', 'auto arm_plan = expected;',
                      'lie_q2_feature64_plan_make(&candidate,&bb,&arm_plan)',
                      'param.gridDim.x==arm_plan.grid.x',
                      'param.blockDim.x==arm_plan.grid.threads']:
            self.assertIn(token, text)
        self.assertLess(text.index('Captured kernel function missing'),
                        text.index('const char* name=hipKernelNameRefByPtr(param.func,d.stream)'))
        self.assertNotIn('param.gridDim.x==expected.grid.x', text)
        self.assertLess(text.index('Wrong or duplicate captured numerical entry'),
                        text.index('Captured kernel geometry differs'))


if __name__ == '__main__':
    unittest.main()
