# SPDX-License-Identifier: MIT
"""CPU fixtures for the historical C8 trace accounting."""
import unittest

from c8_prefill_attention import analyze
from c8_sparse_attention import ARMS, REVERSE, rates, validate_marks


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


class SparseTest(unittest.TestCase):
    def test_per_chunk_placement(self):
        chunks = [f"G01_CHUNK {size} 0 36 0 46 46" for size in (2048, 4096, 6144, 8192)]
        marker = "G01_ATTN head_triple_bitmap_dpp 3 1"
        calls = [chunks[0]] + sum(([marker]*12 + [line] for line in chunks[1:]), [])
        self.assertEqual(validate_marks(chunks*8, False), 0)
        self.assertEqual(validate_marks(calls*8, True), 288)
        for malformed in (calls[1:2]+calls[:1]+calls[2:], calls[:-1], calls[:1]+calls[2:]):
            with self.assertRaises(ValueError):
                validate_marks(malformed + calls*7, True)

    def test_reverse_and_combined(self):
        order = ARMS + REVERSE
        rows = [dict(arm=arm, ns={"decode": ns*10**9})
                for arm, ns in zip(order, (8, 4, 5, 10, 4, 8, 10, 5), strict=True)]
        result = rates(rows, "decode", order)
        self.assertEqual(result["paired_pct"], [100]*4)
        self.assertEqual(result["saved_seconds"], 4.5)
        self.assertFalse(result["loss"])
        with self.assertRaises(ValueError):
            rates(rows[:4], "decode", REVERSE)
        rows[4]["ns"]["decode"] = 20*10**9
        self.assertTrue(rates(rows[4:], "decode", REVERSE)["loss"])

    def test_paired_denominators(self):
        rows = [dict(arm=arm, ns={"decode": ns*10**9})
                for arm, ns in zip(ARMS, (8, 4, 5, 10))]
        result = rates(rows, "decode")
        self.assertEqual(result["paired_pct"], [100, 100])
        self.assertEqual(result["saved_seconds"], 4.5)
        with self.assertRaises(ValueError):
            rates(rows[:3], "decode")


if __name__ == "__main__":
    unittest.main()
