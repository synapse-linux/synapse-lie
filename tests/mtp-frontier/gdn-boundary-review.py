# SPDX-License-Identifier: MIT
from array import array
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/qualification"))
from gdn_boundary_review import check_shift, convolution_lags, read_f32, state_difference


class GdnBoundaryTest(unittest.TestCase):
    def test_lag_order_and_signed_zero(self):
        a = array("f", [1, 2, 3, 4, -0.0, 6])
        b = array("f", [3, 4, -0.0, 6, 7, 8])
        native = convolution_lags(a, 2, False)
        unchanged = convolution_lags(b, 2, False)
        reference = convolution_lags(array("f", [1, 3, -0.0, 2, 4, 6]), 2, True)
        self.assertEqual([x.tobytes() for x in native], [x.tobytes() for x in reference])
        check_shift(native, unchanged)
        with self.assertRaises(ValueError):
            check_shift([], [])
        with self.assertRaises(ValueError):
            check_shift(native, convolution_lags(b, 2, True))
        unchanged[1][0] = 0.0
        with self.assertRaises(ValueError):
            check_shift(native, unchanged)

    def test_recurrent_disagreement_can_cancel(self):
        r = state_difference([3, -1], [1, 0], [4, 3], [4, 3])
        self.assertEqual(r["before_squared_l2"], 5)
        self.assertEqual(r["update_difference_squared_l2"], 5)
        self.assertEqual(r["twice_before_dot_update"], -10)
        self.assertEqual(r["after_squared_l2"], 0)
        r = state_difference([2], [1], [5], [3])
        self.assertEqual(r["after_squared_l2"], 4)
        self.assertEqual(r["twice_before_dot_update"], 2)

    def test_invalid_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            f = Path(temp) / "state.f32"
            f.write_bytes(bytes.fromhex("0000c07f"))
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            for n, pin in [(0, digest), (1, "0" * 64), (1, digest)]:
                with self.assertRaises(ValueError):
                    read_f32(f, n, pin)


if __name__ == "__main__":
    unittest.main()
