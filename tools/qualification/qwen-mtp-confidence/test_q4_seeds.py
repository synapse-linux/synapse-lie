# SPDX-License-Identifier: MIT
"""CPU fixtures for ordered subgroup witnesses and paired rate decisions."""
import unittest
from q4_seeds import decision, groups, NAMES


class SeedChecks(unittest.TestCase):
    def test_completion_count_and_order(self):
        lines = [f"G01_SEED selected={n+1} ready={n} initial=1 batches=1 batched={n} status=0" for n in range(2, 8)]
        self.assertEqual(groups(lines, True), list(range(2, 8)))
        self.assertEqual(groups([], False), [])
        for bad in (lines[1:], lines[::-1], lines+lines[:1],
                    [lines[0].replace("batched=2", "batched=3")]+lines[1:],
                    [lines[0].replace("status=0", "status=1")]+lines[1:]):
            with self.assertRaises(ValueError):
                groups(bad, True)
        with self.assertRaises(ValueError):
            groups(lines, False)

    def test_variation_guard(self):
        rows = {k: dict(per_user=[1], pp=1000, tg=t)
                for k, t in zip(NAMES, [80, 70, 77, 78, 71, 79], strict=True)}
        gate = decision(rows)
        self.assertTrue(gate["follow_up"])
        self.assertLess(gate["summary"]["tg"]["vs_ar"], 0)
        rows[NAMES[2]]["tg"] = 70.5
        self.assertFalse(decision(rows)["follow_up"])
        rows[NAMES[2]]["tg"] = 77
        rows[NAMES[2]]["pp"] = 999
        self.assertFalse(decision(rows)["follow_up"])
        rows[NAMES[2]]["pp"] = 1000
        rows[NAMES[2]]["per_user"] = [2]
        self.assertFalse(decision(rows)["follow_up"])


if __name__ == "__main__":
    unittest.main()
