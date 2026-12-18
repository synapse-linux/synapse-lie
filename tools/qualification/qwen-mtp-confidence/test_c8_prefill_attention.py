# SPDX-License-Identifier: MIT
"""CPU fixtures for the historical C8 trace accounting."""
import unittest

from c8_prefill_attention import analyze


def fixture():
    rows = []

    def add(name, grid=1, ns=1):
        rows.append((len(rows)+1, name, grid, ns))

    for idx in range(32):
        add("EmbedKernel", 2048*256)
        for _ in range(12):
            if idx >= 8:
                for _ in range(4):
                    add("SelectScoreKernel")
                    add("SelectMarkKernel")
            else:
                add("PoolBlocksKernel")
            add("AttentionKernel", 6144, 2)
            add("SigmoidMulKernel")
            for _ in range(4):
                add("RoutedQ2HalfStorageKernel")
        add("mul_mat_vec_q8", 7946240)
        add("Other", ns=1000000)
    return rows


class LedgerTest(unittest.TestCase):
    def test_partition(self):
        ledger = analyze(fixture())["ledger"]
        self.assertEqual(ledger["total"]["attention_ns"], 32*12*2)
        self.assertEqual(ledger["dense"]["kernel_ns"], 8*(2 + 12*8))
        self.assertEqual(ledger["sparse"]["kernel_ns"], 24*(2 + 12*15))

    def test_partial_or_mislabeled(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            analyze(rows[1:])
        with self.assertRaisesRegex(ValueError, "chunk order"):
            analyze(rows[:next(i for i, row in enumerate(rows) if row[1] == "Other")])
        for name in ("mul_mat_vec_q8", "SigmoidMulKernel", "SelectScoreKernel",
                     "RoutedQ2HalfStorageKernel"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                analyze([(i, "Other" if n == name else n, g, t) for i, n, g, t in rows])


if __name__ == "__main__":
    unittest.main()
