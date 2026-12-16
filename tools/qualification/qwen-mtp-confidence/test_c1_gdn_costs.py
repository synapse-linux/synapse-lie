# SPDX-License-Identifier: MIT
import unittest

from c1_gdn_costs import measure, PANEL, SPLIT


def calls(names):
    return [dict(Kernel_Name=s+"()", Start_Timestamp=i*10, End_Timestamp=i*10+4)
            for i, s in enumerate(names)]


class RecurrentCost(unittest.TestCase):
    def test_only_adjacent_projection_counts(self):
        for chain, panel in ((PANEL, True), (SPLIT, False)):
            rows = calls((chain + ["DenseF16GEMMKernel", "CopyKernel"])*36)
            result = measure(rows, panel)
            self.assertEqual((result["calls"], result["device_ns"]), (36*len(chain), 144*len(chain)))

    def test_incomplete_or_mixed_sequence(self):
        for seq in (SPLIT*35, SPLIT*36+PANEL, SPLIT*35+SPLIT[:-1],
                    SPLIT*35+[SPLIT[0], "Unrelated"]+SPLIT[1:]):
            with self.assertRaises(ValueError):
                measure(calls(seq), False)

    def test_stray_gdn_operations_do_not_escape_accounting(self):
        for chain, panel, extra in ((PANEL, True, SPLIT[2]), (SPLIT, False, PANEL[1]),
                                    (PANEL, True, "GdnUnexpectedKernel")):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                measure(calls(chain * 36 + [extra]), panel)
