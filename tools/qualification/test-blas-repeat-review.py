# SPDX-License-Identifier: MIT
"""HOST synthetic comparison controls. They do not execute HIP or inference."""
import array
import json
from pathlib import Path
import tempfile
import unittest
from blas_repeat_review import compare, read, review


class Contract(unittest.TestCase):
    def test_exact_and_rounded(self):
        self.assertEqual(compare([1, -2], [1, -2], [2, 4], 5, True), 0)
        self.assertGreater(compare([1.0000001], [1], [2], 5, False), 0)

    def test_reject_wrong_values(self):
        for actual, ref, scale, exact in [([2], [1], [2], True),
                ([2], [1], [2], False), ([float('nan')], [1], [2], False),
                ([1], [1], [-1], False), ([1], [float('inf')], [2], False),
                ([1], [1], [0], False), ([], [], [], False)]:
            with self.assertRaises(ValueError):
                compare(actual, ref, scale, 5, exact)

    def test_file_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a';p.write_bytes(array.array('f', [1, -2]).tobytes())
            self.assertEqual(list(read(p, 'f', 2)[1]), [1, -2])
            with self.assertRaises(ValueError):read(p, 'f', 1)
            p.write_bytes(array.array('f', [float('nan')]).tobytes())
            with self.assertRaises(ValueError):read(p, 'f', 1)

    def test_missing_runtime_state(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'case-0.json').write_text(json.dumps({}))
            with self.assertRaises(ValueError):review(p)


if __name__ == '__main__':unittest.main()
