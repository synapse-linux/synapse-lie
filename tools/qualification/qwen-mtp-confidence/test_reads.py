# SPDX-License-Identifier: MIT
"""Host-only negative controls for exact Q4 lookahead accounting."""
import unittest

from owner_timing import verify_policy
from reads import consume, rates


def fixture(status=0):
    rows = []
    for user in range(8):
        for end in range(2048, 8193, 2048):
            if end > 2048:
                rows.append([user, end, 1, 0, status])
            rows.append([user, end, 0, int(end > 2048 and not status), 0])
    return rows


class Reads(unittest.TestCase):
    def test_timing_does_not_accept_trace_runs(self):
        admitted = ["G01_OWNER cold-exclusive"]
        verify_policy(admitted)
        for invalid in ([], admitted*2, ["G01_OWNER inherited"]):
            with self.assertRaisesRegex(ValueError, "owner"):
                verify_policy(invalid)
        for tag in ("G01_READ", "G01_INTERVALS", "G01_SEED", "G01_EVENT", "G01_INVALID"):
            with self.assertRaisesRegex(ValueError, "observer"):
                verify_policy(admitted+[tag+" []"])

    def test_promoted_and_declined(self):
        self.assertEqual(consume(fixture())["per_prompt"], [3]*8)
        refused = consume(fixture(7))
        self.assertEqual((refused["refused"], refused["promotions"]), (24, 0))
        demand = [r for r in fixture(7) if not r[2]]
        self.assertEqual(consume(demand)["hints"], 0)

    def test_wrong_owner_frontier_failure_and_duplicates(self):
        for col, value in [(0, 1), (1, 6144), (4, 3)]:
            broken = fixture()
            broken[1][col] = value
            with self.assertRaisesRegex(ValueError, "hint"):
                consume(broken)
        with self.assertRaisesRegex(ValueError, "extra"):
            consume(fixture()+fixture()[:1])

    def test_no_phantom_or_lost_promotion(self):
        for rc in (0, 7):
            rows = fixture(rc)
            rows[2][3] ^= 1
            with self.assertRaisesRegex(ValueError, "promotion"):
                consume(rows)
        with self.assertRaisesRegex(ValueError, "promotion"):
            consume(fixture()[:-1])

    def test_abba_order_and_control_spread(self):
        rows = {k: dict(tg=t, pp=100, wall_rate=70) for k, t in zip("abcd", (100, 140, 108, 110))}
        result = rates(rows)
        self.assertGreater(result["tg"]["gain"], 0)
        self.assertFalse(result["tg"]["both_above_spread"])
        self.assertTrue(result["pp"]["both_within_loss_limit"])
        self.assertFalse(result["pp"]["both_above_spread"])


if __name__ == "__main__":
    unittest.main()
