# SPDX-License-Identifier: MIT
import json
import unittest

from instrument import generate
from review import CHECKS, compose

scope = {"json": json, "hashlib": __import__("hashlib")}
exec(CHECKS, scope)


def stream(mode, arm):
    for i in range(10):
        mtp = int(mode == "mtp")
        auto = int(i < 4 or arm == "trial")
        common = i < 4 or (auto and not mtp)
        row = [i*2048, mtp, mtp, auto, auto*31, 36*common, 47*common, 48*auto, 0]
        yield "G01_ACQUIRE []"
        yield "G01_PROFILE " + json.dumps(row)
        yield "G01_CLOSE []"


class Profile(unittest.TestCase):
    def test_pins(self):
        for fn in (generate, compose):
            with self.assertRaises(ValueError):
                fn(b"modified source")

    def test_mode_and_route(self):
        check = scope["profiles"]
        for mode in ("ar", "mtp"):
            for arm in ("base", "trial"):
                lines = list(stream(mode, arm))
                self.assertEqual(len(check(lines, mode, arm)), 10)
                for pos in range(9):
                    rows = lines.copy()
                    fields = json.loads(rows[13].split(" ", 1)[1])
                    fields[pos] = 49 if pos == 6 else fields[pos] + 1
                    rows[13] = "G01_PROFILE " + json.dumps(fields)
                    with self.assertRaises(AssertionError):
                        check(rows, mode, arm)
                with self.assertRaises(AssertionError):
                    check(lines[1:], mode, arm)

    def test_divergence(self):
        ids = list(range(128))
        check = scope["compare_ids"]
        counts = [0, 0, 128]
        self.assertIsNone(check(ids, ids, counts, counts)["first_difference"])
        row = check(ids[:-1]+[0], ids, counts, [1, 0, 128])
        self.assertEqual(row["first_difference"], 127)
        self.assertEqual(row["differences"], 1)
        self.assertFalse(row["counts_equal"])
        with self.assertRaises(AssertionError):
            check(ids[:-1], ids, counts, counts)
