# SPDX-License-Identifier: MIT
"""CPU fixtures for ordered subgroup witnesses and paired rate decisions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from q4_seeds import check_inputs, decision, groups, NAMES
from report import sha
from q4_transfer import ARMS, decision as transfer


class SeedChecks(unittest.TestCase):
    def test_archived_observer_and_object_must_both_match(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("observer.c", "observer.o"):
                (root/name).write_text(name)
            hashes = {p.name: sha(p) for p in root.iterdir()}
            with patch("q4_seeds.OBSERVER", hashes["observer.c"]):
                check_inputs(root, hashes)
                with self.assertRaises(ValueError):
                    check_inputs(root, {"observer.c": hashes["observer.c"]})
                for name in hashes:
                    (root/name).write_text("changed")
                    with self.assertRaises(ValueError):
                        check_inputs(root, hashes)
                    (root/name).write_text(name)
            with self.assertRaises(ValueError):
                check_inputs(root, hashes)

    def test_transfer_requires_same_work(self):
        rows = {arm: dict(per_user=[1, 2], pp=1000, tg=rate,
                          reached=list(range(2, 8)) if arm in ("b", "c") else [])
                for arm, rate in zip(ARMS, (78, 70, 77, 78, 71), strict=True)}
        self.assertTrue(transfer(rows, None)["follow_up"])
        self.assertFalse(transfer(rows, False)["follow_up"])
        for arm in ("b", "c"):
            rows[arm]["per_user"] = [2, 1]
        gate = transfer(rows, True)
        self.assertTrue(gate["stable"])
        self.assertFalse(gate["matched"])
        self.assertFalse(gate["follow_up"])

    def test_transfer_rejects_missing_split_and_pp_loss(self):
        rows = {arm: dict(per_user=[1], pp=1000, tg=rate, reached=list(range(2, 8)))
                for arm, rate in zip(ARMS, (72, 70, 77, 78, 71), strict=True)}
        rows["b"]["reached"].pop()
        self.assertFalse(transfer(rows, True)["follow_up"])
        rows["b"]["reached"].append(7)
        rows["b"]["pp"] = 999
        gate = transfer(rows, True)
        self.assertTrue(gate["tg"]["passed"])
        self.assertFalse(gate["pp"]["passed"])
        self.assertFalse(gate["follow_up"])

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
