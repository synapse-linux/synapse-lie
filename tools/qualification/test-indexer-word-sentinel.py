# SPDX-License-Identifier: MIT
"""Native-body extraction controls; not HIP compilation or GPU qualification."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('word_sentinel', Q/'indexer-word-sentinel-compose.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Sentinel(unittest.TestCase):
    def test_exact_native_body_and_distinct_unlinked_identity(self):
        raw = (Q.parents[1]/'kernels/hip/qwen_flash/indexer.hpp').read_bytes()
        generated, receipt = m.compose(raw)
        self.assertTrue(receipt['native_numerical_body_exact'])
        self.assertFalse(receipt['native_control_rebuilt'])
        self.assertFalse(receipt['sentinel_linked'])
        text = generated.decode()
        self.assertEqual(text.count('atomicOr('), 2)
        self.assertEqual(text.count('__global__ void '), 1)
        self.assertEqual(text.count('IndexerWordMarkSentinelKernel'), 2)
        self.assertNotIn('lie_qwen_indexer_word_select(', text)
        self.assertIn('extern "C" bool lie_hip_qwen_indexer_word_mark_sentinel(', text)

    def test_wrong_inverse_does_not_become_a_native_control(self):
        raw = (Q.parents[1]/'kernels/hip/qwen_flash/indexer.hpp').read_bytes()
        candidate, receipt = m.parent.compose(raw)
        anchor = b'const bool windowed = complete >= 4096;'
        self.assertEqual(candidate.count(anchor), 1)
        bad = candidate.replace(anchor, b'const bool windowed = complete > 4096;')
        with patch.object(m.parent, 'compose', return_value=(bad, receipt)):
            with self.assertRaisesRegex(ValueError, 'native mark body differs'):
                m.compose(raw)
        for bad in (b'', raw[:-1], raw.replace(b'4096', b'4095', 1)):
            with self.assertRaises(ValueError):
                m.compose(bad)


if __name__ == '__main__':
    unittest.main()
