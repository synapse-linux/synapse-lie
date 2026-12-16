# SPDX-License-Identifier: MIT
import json
import unittest

from c1_index_storage import CONTEXT, ORIGINAL, admitted, footprint


class IndexStorage(unittest.TestCase):
    def test_exact_powers(self):
        for n in (1, 2048, 4096, 262144):
            for draft in (False, True):
                current = footprint(n, draft)
                self.assertEqual(current["modulus"], n)
                self.assertEqual(current["prior"], current["compact"])

    def test_capacity_boundary(self):
        for draft in (False, True):
            power = footprint(262144, draft)
            following = footprint(262145, draft)
            self.assertEqual(following["modulus"], 524288)
            self.assertEqual(following["compact"]-power["compact"], (12+draft)*(2048+512))
            self.assertEqual(footprint(CONTEXT, draft)["padding"], (1609820160, 1743971840)[draft])
            for n in (4095, 4097, 262143, 262145, CONTEXT):
                plan = footprint(n, draft)
                mask = plan["modulus"]-1
                self.assertEqual((n-1) & mask, n-1)
                self.assertEqual((n//4*4-1) & mask, n//4*4-1)

    def test_reject_stale_admission(self):
        def log(size):
            panel = dict(state="ready", consumer="panel", slots=96, pack_calls=96,
                         mirror_bytes=629145600, future_session_bytes=size)
            return ["LIE_HC_UP_PANEL_MODEL "+json.dumps(panel)]
        for mode, size in (("ar", 8376493076), ("mtp", 9333861652)):
            self.assertEqual(admitted(log(size), mode, True), size)
            with self.assertRaises((ValueError, AssertionError)):
                admitted(log(ORIGINAL[mode]), mode, True)
            with self.assertRaises((ValueError, AssertionError)):
                admitted(log(size), mode, False)


if __name__ == "__main__":
    unittest.main()
