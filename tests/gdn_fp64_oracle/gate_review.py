# SPDX-License-Identifier: MIT
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/qualification"))
from gdn_gate_review import backward_key_update, decay, sigmoid


class GateReviewTest(unittest.TestCase):
    def test_scalar_limits(self):
        self.assertEqual(sigmoid(0), 0.5)
        self.assertEqual(sigmoid(-1200), 0.0)
        self.assertEqual(sigmoid(1200), 1.0)
        self.assertEqual(decay(4.0, -4.0, -1.0), 0.5)

    def test_final_query_direction(self):
        # The rows of the first map are [1/2, 0] and [0, 1]. The second
        # map has diagonal 3/8 and off-diagonal -1/8. They do not commute.
        def apply_first(v):
            return backward_key_update(v, [1, 0], 1, 0.5)

        def apply_second(v):
            return backward_key_update(v, [0.5, 0.5], 0.5, 1)

        query = [1, 2]
        self.assertEqual(apply_first(apply_second(query)), [1/16, 5/8])
        self.assertEqual(apply_second(apply_first(query)), [-1/16, 11/16])


if __name__ == "__main__":
    unittest.main()
