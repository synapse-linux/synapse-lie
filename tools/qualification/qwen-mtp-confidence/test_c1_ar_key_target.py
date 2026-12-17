# SPDX-License-Identifier: MIT
"""Counterexamples for the two independent phase gates and exact frontiers."""
import unittest

from c1_ar_key_target import decision, phase, require_frontiers, require_path
from c1_ar_key_quality import submissions


def change(*delta):
    return phase([100] * 4, [100 + x for x in delta])


class KeyTarget(unittest.TestCase):
    def test_returned_calls_are_shape_and_mode_specific(self):
        hits = ["G01_KEY prefetch 1 1"] * 36
        self.assertEqual(submissions("mtp-control", hits)["returned"], 36)
        self.assertEqual(submissions("ar-prefetch", hits)["route"], "prefetch")
        for last in ("", "G01_KEY ordinary 1 1", "G01_KEY prefetch 1 0", "G01_KEY prefetch 0 1"):
            with self.assertRaises(ValueError):
                submissions("ar-prefetch", hits[:-1] + [last])
        with self.assertRaises(ValueError):
            submissions("ar-control", hits)

    def test_order_and_control_spread(self):
        flat = change(0, 0, 0, 0)
        self.assertTrue(decision(change(1, 1, 2, -1), flat)["pp_pass"])
        self.assertFalse(decision(change(1, 1, 0.4, -1), flat)["pp_pass"])
        self.assertFalse(decision(change(1, -0.5, 1, -0.5), flat)["pp_pass"])
        noisy = phase([100, 103, 100, 103], [101, 104, 101, 104])
        self.assertEqual(noisy["wins"], 4)
        self.assertFalse(decision(noisy, flat)["pp_pass"])

    def test_guard_does_not_hide_pp(self):
        gain = change(1, 1, 1, 1)
        for loss in (change(1, 1, 1, -2.01), change(-1.1, -1.1, -1.1, 0)):
            self.assertEqual(decision(gain, loss), dict(pp_pass=True, tg_guard=False))
        self.assertTrue(decision(gain, change(-2, -1, -1, 1))["tg_guard"])

    def test_bad_pair(self):
        for bad in ([1, 1, 1], [1, 1, 1, 0], [1, 1, 1, float("nan")]):
            with self.assertRaises(ValueError):
                phase([1] * 4, bad)

    def test_wrong_state_and_mode(self):
        ar = dict(logits="x", state_sha256="y")
        mtp = dict(logits="x", state_sha256="z")
        previous = {"ar-base": ar, "mtp-trial": mtp}
        current = {"ar-base": ar, "ar-trial": ar, "mtp-base": mtp}
        require_frontiers(current, previous)
        for wrong in (mtp, dict(ar, logits="Y"), dict(ar, state_sha256="Z")):
            with self.assertRaises(ValueError):
                require_frontiers(dict(current, **{"ar-trial": wrong}), previous)
        with self.assertRaises(ValueError):
            require_frontiers(previous, previous)


class KeyDispatchTests(unittest.TestCase):
    def test_returned_targets(self):
        for variant in "ABM":
            path = "ordinary" if variant == "A" else "prefetch"
            rows = [f"G01_KEY {path} 1 1"] * 12
            require_path(rows, variant, True)
            require_path([], variant, False)
            for other in (rows[:-1], rows + rows[:1], rows[1:] + [f"G01_KEY {path} 0 1"],
                          rows[1:] + [f"G01_KEY {path} 1 0"], ["G01_KEY wrong 1 1"] * 12):
                with self.assertRaises(ValueError):
                    require_path(other, variant, True)
            with self.assertRaises(ValueError):
                require_path(rows, variant, False)


if __name__ == "__main__":
    unittest.main()
