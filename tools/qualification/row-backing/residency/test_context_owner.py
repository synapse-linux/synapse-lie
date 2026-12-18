# SPDX-License-Identifier: MIT
import unittest

from context_owner import METRICS, ORDER, compare, witness


class ContextWalk(unittest.TestCase):
    def test_one_retirement_per_increment(self):
        for mode, n in [("ar", 12), ("mtp", 13)]:
            rows = [
                f"G01_CONTEXT arrays={3*n} logical={n*(2048*262273 + 512*524288)} "
                f"first={n*2560*16384} high={i*2048+128} grown=0" for i in range(1, 5)]
            self.assertEqual(len(witness(rows, mode, True)), 4)
            self.assertEqual(witness([], mode, False), [])
            for wrong in (rows[-1:], rows*2, rows[::-1], rows[:3]+[rows[-1]+"!"],
                          [x.replace("grown=0", "grown=1") for x in rows],
                          [x.replace("first=", "first=1") for x in rows]):
                with self.assertRaises((ValueError, AssertionError)):
                    witness(wrong, mode, True)
            with self.assertRaises((ValueError, AssertionError)):
                witness(rows, mode, False)

    def test_both_pairs_and_all_costs(self):
        runs = {k: {"ns": dict.fromkeys(METRICS, 2 if k.startswith("pages") else 3)}
                for k in ORDER}
        self.assertTrue(compare(runs)["diagnostic_pass"])
        for metric in ("pp", "wait", "load", "restore", "tg"):
            runs["pages-b"]["ns"][metric] = 3 if metric in ("wait", "pp") else 5
            self.assertFalse(compare(runs)["diagnostic_pass"])
            runs["pages-b"]["ns"][metric] = 2
        del runs["eager-a"]
        with self.assertRaises((ValueError, AssertionError)):
            compare(runs)
