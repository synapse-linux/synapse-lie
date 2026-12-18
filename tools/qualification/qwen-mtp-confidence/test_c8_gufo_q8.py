# SPDX-License-Identifier: MIT
"""Counterexamples for the synthetic and original-weight Q8 comparison."""
import unittest
from c8_gufo_q8 import B, ORDER, compare, device_samples, marks


def fixture():
    shapes = [dict(pattern=p, width=n, matched=n*2560)
              for p in (1, 2, 3, 0) for n in range(9, 17)]
    permutations = ("012", "210", "120", "021", "201", "102")
    return shapes + [dict(order=i, arm=int(arm), calls=32, ms=3-int(arm))
                     for i, order in enumerate(permutations) for arm in order]


def samples():
    trials = []
    for arm in ORDER:
        ns = (99 if arm == B else 110)*10**6
        trials.append(dict(name=f"q2-{arm}-1-bench", arm=arm,
                           ns=dict(prefill=100*10**6, decode=ns, wall=300*10**6),
                           executor_calls=99, accepted=330, drafted=686, service_ns=ns,
                           calls_by_user=[86]*2+[87]*6))
    return trials


class Projection(unittest.TestCase):
    def test_device(self):
        result = device_samples(fixture())
        self.assertEqual(result["medians_us"], [93.75, 62.5, 31.25])
        self.assertEqual(result["matched"], 1024000)

    def test_bad_device(self):
        for i, key, value in ((0, "matched", 0), (12, "pattern", 3), (35, "arm", 0),
                              (40, "calls", 64), (41, "ms", float("inf")), (47, "ms", 0)):
            inventory = fixture()
            inventory[i][key] = value
            with self.assertRaises(ValueError):
                device_samples(inventory)

    def test_routing(self):
        widths = [2, 8, 9]+[10]*9+[16]*76
        lines = [f"G01_Q8 8 6144 2560 {n} 0 0" for n in widths[2:] for _ in range(48)]
        self.assertEqual(marks(lines, widths, True), 4128)
        self.assertEqual(marks([], widths, False), 0)
        for trace, enabled in ((lines[:-1], True), (lines, False), (lines[::-1], True),
                               (lines[1:]+["G01_Q8 8 6144 2560 16 1 0"], True)):
            with self.assertRaises(ValueError):
                marks(trace, widths, enabled)

    def test_phase_isolation(self):
        data = samples()
        result = compare(data)
        self.assertTrue(result["both_orders_improved"])
        self.assertEqual(result["losses"], [])
        data[4]["ns"]["prefill"] *= 2
        self.assertEqual(compare(data)["losses"], ["reverse/prefill", "both/prefill"])
        data[4]["ns"]["decode"] = data[4]["service_ns"] = 140*10**6
        self.assertFalse(compare(data)["both_orders_improved"])

    def test_changed_work_or_order(self):
        for key in ("accepted", "drafted", "service_ns", "executor_calls"):
            data = samples()
            data[1][key] += 1
            with self.assertRaises(ValueError):
                compare(data)
        data = samples()
        data[0], data[1] = data[1], data[0]
        with self.assertRaises(ValueError):
            compare(data)


if __name__ == "__main__":
    unittest.main()
