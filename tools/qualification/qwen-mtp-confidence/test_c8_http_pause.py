# SPDX-License-Identifier: MIT
"""Counterexamples for the owner-clock interval report, without a provider."""
import unittest

from c8_http_pause import spans


def fixture(disk=False, fault=None):
    rows = []
    offset = int(disk)

    def event(kind, ids, status=0):
        n = len(rows)+1
        rows.append((n, 10*n, kind, status, [(i-offset, 0, 0, status) for i in ids]))

    six = list(range(3,9))
    seven = six+[10]
    eight = seven+[11]

    def batch(ids):
        event(3,ids)
        event(4,ids)

    def capture():
        event(7,[11])
        event(8,[11])

    batch(six)
    event(12,[9])
    event(1,[9])
    event(2,[9],4)
    if fault == "early":
        batch(six)
    event(13,[9],4)
    batch(six if fault != "lost" else six[:-1])
    batch(seven)
    event(12,[11])
    event(1,[11])
    event(2,[11])
    if fault == "second":
        event(1,[10])
        event(2,[10])
    if not disk:
        capture()
    event(13,[11])
    if disk:
        batch(seven if fault != "pending" else eight)
        capture()
    batch(eight)
    return rows,offset


class Pauses(unittest.TestCase):
    def test_release(self):
        for disk in (False, True):
            with self.subTest(disk=disk):
                trial = spans(*fixture(disk))
                self.assertEqual(trial["cancel"]["resume_ns"], 10)
                row = trial["replacement"]
                self.assertEqual(row["width"], 7 if disk else 8)
                self.assertEqual(row["wide_ns"], 50 if disk else 10)
                self.assertEqual(row["intervening"], int(disk))

    def test_reject(self):
        for fault in ("early","lost","second","pending"):
            with self.subTest(fault=fault), self.assertRaises((ValueError, AssertionError)):
                spans(*fixture(True,fault))


if __name__ == "__main__":
    unittest.main()
