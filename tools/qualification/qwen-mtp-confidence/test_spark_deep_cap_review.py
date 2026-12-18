# SPDX-License-Identifier: MIT
import unittest

from spark_deep_cap_review import LIMIT, lifetimes, observations, predict


class PressureControls(unittest.TestCase):
    def setUp(self):
        self.guard = {(131072, 2048): LIMIT,
                      **{(n, 2048): LIMIT+1 for n in range(133120, 147457, 2048)},
                      (149067, 1611): 643923968}
        self.base = dict.fromkeys(self.guard, LIMIT-1)

    def test_decisions_are_per_window(self):
        expected, drops = predict(self.base, self.guard)
        self.assertEqual(len(drops), 8)
        self.assertEqual(expected[131072, 2048], (7, LIMIT))
        self.assertEqual(expected[133120, 2048], (6, LIMIT-1))
        self.assertEqual(expected[149067, 1611], (7, 643923968))

    def test_reject_over_budget_and_different_shapes(self):
        self.base[133120, 2048] = LIMIT+1
        with self.assertRaisesRegex(ValueError, "does not fit"):
            predict(self.base, self.guard)
        del self.base[133120, 2048]
        with self.assertRaisesRegex(ValueError, "different control"):
            predict(self.base, self.guard)

    def test_retire_before_reopening(self):
        sequence = """G01_HTTP trace 1 1 0 1 1 0 47 0
G01_BUDGET 100 5 80
G01_HTTP trace 2 2 0 1 1 47 47 0
G01_HTTP trace 3 4 0 1 1 48 1 0
G01_RUNTIME retired
G01_HTTP trace 4 1 0 1 10 0 45 0
G01_BUDGET 100 5 80
G01_HTTP trace 5 2 0 1 10 45 45 0
G01_HTTP trace 6 4 0 1 10 46 1 0
G01_RUNTIME retired"""
        self.assertEqual(lifetimes(sequence, True), ([[100, 5, 80]]*2, [3, 6]))
        for old, new in (("100 5 80", "100 5 90"), ("G01_RUNTIME retired", ""),
                         ("1 10 0 45", "1 9 0 45"), ("G01_BUDGET", "G01_RUNTIME retired")):
            with self.subTest(field=old), self.assertRaises(ValueError):
                lifetimes(sequence.replace(old, new, 1), True)

    def test_ignore_cohort_capacity(self):
        log = ("G01_HTTP begin 133120\nG01_QSA pp 2048 12 7 778842368 10 20\n"
               "G01_HTTP end 0\nG01_QSA pp 8 12 0 64000 10 20\n")
        self.assertEqual(observations(log), {(133120, 2048): 778842368})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            observations(log+log.replace("778842368", "777000000"))


if __name__ == "__main__":
    unittest.main()
