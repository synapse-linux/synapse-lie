# SPDX-License-Identifier: MIT
"""Counterexamples for the lifetime cost gate. No backend execution."""
import unittest

from horizon import paired, phases


def capture(sized=False, acquisition=2, total=100):
    run = dict(owner=[], points=[])
    samples = []
    for n in range(2048, 20481, 2048):
        run["points"].append(dict(depth=n, restore=10 if sized or n < 16384 else 15, request=total,
                                  payload=n*2, pp=20, tg=40))
        run["owner"].append(dict(depth=n, mapped=1024 if n >= 12288 else 512,
                                 acquire_ns=acquisition, close_ns=3))
        samples.append(dict(queue=0, outside=20, growth=0 if sized or n < 12288 else 5))
    run["durations"] = phases(run, dict(samples=samples))
    run["ns"] = dict(load=50)
    return run


class MappingCost(unittest.TestCase):
    def test_shift_and_noise(self):
        fixed = capture()
        lower = paired(fixed, capture(True, 3, 99))
        self.assertTrue(lower["passed"])
        self.assertEqual(lower["intervals"]["16–20K"]["combined"], -12)
        self.assertEqual([x["request"] for x in lower["intervals"].values()], [-1, -4, -1, -1, -3])
        self.assertEqual(lower["full"]["request"], -10)
        self.assertFalse(paired(fixed, capture(True, 9, 99))["passed"])
        self.assertFalse(paired(fixed, capture(True, 3, 101))["passed"])

    def test_unchanged_restore_is_insufficient(self):
        fixed, sized = capture(), capture(True)
        for row in fixed["durations"]:
            row["restore"] = 10
        self.assertFalse(paired(fixed, sized)["passed"])

    def test_load_separate_from_request(self):
        fixed, sized = capture(), capture(True, 4, 99)
        sized["ns"]["load"] += 12
        outcome = paired(fixed, sized)
        self.assertTrue(outcome["passed"])
        self.assertEqual(outcome["full"]["load_and_jobs"], 2)

    def test_mismatch_and_overlapping_clocks(self):
        for table, field in (("owner", "mapped"), ("points", "payload"), ("durations", "growth")):
            sized = capture(True)
            sized[table][-1][field] += 1
            with self.assertRaises((ValueError, AssertionError, RuntimeError)):
                paired(capture(), sized)
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            capture(True, 18)
