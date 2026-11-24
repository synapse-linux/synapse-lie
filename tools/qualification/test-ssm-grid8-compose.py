# SPDX-License-Identifier: MIT
import importlib.util
import unittest
from pathlib import Path
Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ssm_grid8_composer', Q / 'ssm-grid8-compose.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Composition(unittest.TestCase):
    def setUp(self):
        self.raw = (Q.parents[1] / 'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()

    def test_one_coordinate_edit(self):
        actual, proof = m.compose(self.raw)
        parent, _ = m.base.grid.compose(self.raw)
        self.assertEqual(actual.replace(m.AFTER.encode(), m.BEFORE.encode()), parent)
        self.assertTrue(proof['reverse_projection_exact'])
        self.assertEqual(actual.count(b'__syncthreads()'), parent.count(b'__syncthreads()'))

    def test_missing_or_ambiguous_anchor_refused(self):
        for raw in [self.raw.replace(m.base.grid.BEFORE.encode(), b''),
                    self.raw + m.base.grid.BEFORE.encode()]:
            with self.assertRaises(ValueError):
                m.compose(raw)

    def test_no_recomposition(self):
        actual, _ = m.compose(self.raw)
        with self.assertRaises(ValueError):
            m.compose(actual)


if __name__ == '__main__':
    unittest.main()
