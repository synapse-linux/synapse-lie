# SPDX-License-Identifier: MIT
import unittest
from pathlib import Path

import c8_q4_cross as cross
from c8_q4_cross_result import paired


class C8Cross(unittest.TestCase):
    def test_complementary_delta(self):
        def chunk(user, flag):
            return dict(user=user, enabled=bool(flag), call_ns=100 + user - flag,
                        wait_ns=10 + flag, outside_wait_ns=90 + user - 2*flag)
        a = [chunk(i, i%2) for i in range(8)]
        b = [chunk(i, 1-i%2) for i in range(8)]
        data = paired(a, b)
        self.assertEqual(data["faster"], 8)
        self.assertEqual(data["median_delta_ns"], dict(call_ns=-1, wait_ns=1, outside_wait_ns=-2))
        with self.assertRaises(ValueError):
            paired(a, a)
        with self.assertRaises(ValueError):
            paired(a, b[::-1])
        a[0]["wait_ns"] += 1
        with self.assertRaises(ValueError):
            paired(a, b)

    def test_mask(self):
        trial = cross.reviewer()
        self.assertEqual(len(trial.ORDER), 4)
        launch = trial.commands(Path("/test/run"), "model")
        for mode in ("ar", "mtp"):
            a, b = [v for v in launch if v["name"].startswith(mode+"-")]
            self.assertTrue(all(x != y for x, y in zip(a["env"]["G01_C8_ORDER"],
                                                        b["env"]["G01_C8_ORDER"], strict=True)))
            for step in (a, b):
                self.assertEqual(step["env"][trial.SWITCH], "1")
                self.assertEqual("--mtp" in step["argv"], mode == "mtp")
        self.assertEqual(cross.native.LABEL, "g01-q4-c8-prompt-20261217-r1")

    def test_clocks(self):
        io = [0, 1, 0, 0, 0, 123, 2, 0]
        ple = [0, 1, 32768, 5242880, 10, 25, 12, 16, 20, 32, 34, 120]
        route = [0, 1, 12, 12, 12, 40, 100]
        row = cross.measure(ple, io, route, 0, 1)
        self.assertEqual([row[k] for k in ("call_ns", "wait_ns", "pending_ns", "outside_wait_ns")],
                         [108, 12, 5, 96])
        for index in (0, 1, 2, 3, 4, 5, 6):
            bad = route.copy()
            bad[index] = 1000
            with self.assertRaises(ValueError):
                cross.measure(ple, io, bad, 0, 1)
        ple[8:10] = [0, 0]
        with self.assertRaises(ValueError):
            cross.measure(ple, io, route, 0, 1)
        ple[5] = 11
        self.assertEqual(cross.measure(ple, io, route, 0, 1)["wait_ns"], 0)
