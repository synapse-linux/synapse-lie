# SPDX-License-Identifier: MIT
"""Counterexamples for the C1 row readiness and read boundaries."""
import unittest
from c1_prompt_io import measure


class ReaderTest(unittest.TestCase):
    def setUp(self):
        self.p = dict(prep=1, submit=2, submitted=3, sent=4, begin=5, ready=15, need=10,
                      joined=16, end=50, publish=60, wait=1, direct=0, status=0, io_failures=0,
                      readers=32, row_bytes=320, rows=32768, unique_rows=20000, cache_hits=19000,
                      read_bytes=320000, read_calls=1000, overhead=1)
        for k, v in zip(("prep", "submit", "sent", "begin", "joined", "end", "publish"),
                        (100, 100, 110, 110, 130, 170, 500), strict=True):
            self.p[k + "_bytes"] = v

    def test_partial_overlap(self):
        result = measure(self.p, 50)
        self.assertEqual(result["wait_for_ready_ns"], 5)
        self.assertEqual(result["join_ns"], 6)
        self.assertEqual(result["row_service_ns"], 12)
        self.assertEqual(result["outside_join_ns"], 44)

    def test_prepared_early_and_racing_nonblocking_completion(self):
        self.assertEqual(measure(dict(self.p, ready=6), 50)["wait_for_ready_ns"], 0)
        self.assertEqual(measure(dict(self.p, wait=0), 50)["wait_for_ready_ns"], 0)

    def test_process_counters_exclude_first_decode(self):
        result = measure(self.p, 50)
        self.assertEqual(result["physical_pp_bytes"], 70)
        self.assertEqual(result["physical_after_join_bytes"], 40)
        self.assertEqual(result["first_publish_bytes"], 330)
        self.assertEqual(result["reader_bytes"], 320000)

    def test_invalid_order_or_missing_reads(self):
        for change in (dict(ready=17), dict(submitted=1), dict(joined_bytes=99),
                       dict(cache_hits=1), dict(direct=1), dict(read_bytes=0), dict(status=3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                measure(dict(self.p, **change), 50)
        with self.assertRaises(ValueError):
            measure(self.p, 48)

    def test_require_actual_reuse_without_creation(self):
        from c1_prompt_io import check_storage
        record = ("LIE_QWEN_ROW_STORAGE status=0 selected=1 reused=1 bytes=102400491520 "
                  "copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0")
        check_storage([record], True)
        with self.assertRaises(ValueError):
            check_storage([record], False)
        for key in ("reused=1", "copy_ns=0", "close_status=0"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_storage([record.replace(key, key[:-1] + "2")], True)
