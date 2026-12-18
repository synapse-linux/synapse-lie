# SPDX-License-Identifier: MIT
"""Offline checks for Q2_K verifier selection and numeric rejection."""
from pathlib import Path
import runpy
import unittest

replay = runpy.run_path(str(Path(__file__).resolve().parents[1] / "report-g01-c8-down.py"))


class DotTests(unittest.TestCase):
    def test_require_both_orders_against_both_controls(self):
        fixed = {"order_pct": [-1, -3]}
        def selected(orders, wins=25):
            packed = {"order_pct": orders, "improved": wins}
            return replay["dot_gate"]({"packed": packed, "fixed": fixed})
        self.assertTrue(selected([-2, -4]))
        self.assertFalse(selected([-2, -2]))
        self.assertFalse(selected([-1, -4]))
        self.assertFalse(selected([-2, -4], wins=24))
        fixed["order_pct"] = [5, 5]
        self.assertFalse(selected([1, 1]))

    def test_incomplete_numeric_trial_rejected(self):
        lines = ["variant 2", "packing 1 0 11520", "exact 1 0 2560"]
        with self.assertRaisesRegex(ValueError, "result words"):
            replay["replay"](lines, ["fixed"], [], False)
        lines[-1] = "exact 1 0 25600"
        with self.assertRaises(StopIteration):
            replay["replay"](lines, ["fixed"], [], False)


if __name__ == "__main__":
    unittest.main()
