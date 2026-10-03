# SPDX-License-Identifier: MIT
"""Versioned metadata fixtures only; no model/device/library imports."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

path = Path(__file__).resolve().parents[1]/'adapters/tensorfold/lie_tensorfold_path.py'
spec = importlib.util.spec_from_file_location('complete_path_metadata', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Geometry(unittest.TestCase):
    def test_modern_converged_scratch_is_not_chunk_size(self):
        engine = NS(prefill_rows=2048,multi=NS(pbuf=NS(rows=2083)),e=None)
        self.assertEqual(module.prefill_geometry(engine,'v0.6.1'),(2048,2083))

    def test_legacy_multi_has_no_engine_chunk_attribute(self):
        engine = NS(multi=NS(pbuf=NS(rows=2048)),e=None)
        self.assertEqual(module.prefill_geometry(engine,'v0.3.6.3'),(2048,2048))

    def test_single_slot_versions(self):
        for version in ('v0.3.6.3','v0.6.1'):
            engine = NS(prefill_rows=2048,multi=None,e=NS(prefill_rows=2048,pbuf=NS(rows=2048)))
            self.assertEqual(module.prefill_geometry(engine,version),(2048,2048))

    def test_unknown_version_refused(self):
        engine = NS(multi=NS(pbuf=NS(rows=2048)),e=None)
        with self.assertRaises(ValueError):module.prefill_geometry(engine,'v0.6.0')


if __name__ == '__main__':
    unittest.main()
