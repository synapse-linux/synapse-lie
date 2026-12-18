# SPDX-License-Identifier: MIT
from pathlib import Path
import tempfile
import unittest

from c8_pending_head import TAG, delta_bytes, markers, verify_boundaries, volume_delta


class PendingHead(unittest.TestCase):
    def test_free_space_is_measured_from_admission(self):
        first = "vol 100 30 70 30% /home"
        last = "vol 100 40 60 40% /home"
        self.assertEqual(volume_delta(first, 77, last, 50), -17)
        self.assertEqual(volume_delta(first, 51, last, 50), 9)
        for value in (49, 101):
            with self.assertRaises(ValueError):
                volume_delta(first, value, last, 50)
        with self.assertRaises(ValueError):
            volume_delta(first, 77, last.replace("vol", "other"), 50)

    def test_only_the_surviving_serial_row_needs_a_head(self):
        records = [("deferred", 8193, 0), ("deferred", 8313, 92),
                   ("materialized", 8313, 92), ("deferred", 8319, 92)]
        verify_boundaries(records)
        for bad in [records[:2]+records[3:], records+[("materialized", 8319, 92)],
                    records[1:], records[::-1], records[:-1]]:
            with self.assertRaises(ValueError):
                verify_boundaries(bad)

    def test_stage_cost_is_changed_blocks_only(self):
        with tempfile.TemporaryDirectory() as work:
            a, b = Path(work)/"old", Path(work)/"new"
            a.write_bytes(b"abcdefghij")
            for image, written in [(b"abcdefghij", 0), (b"abc", 0), (b"abcdEFGHij", 4),
                                   (b"Xbcdefghij", 4), (b"abcdefghiJ", 2),
                                   (b"abcdefghijk", 3), (b"abcdefghijklmn", 6)]:
                b.write_bytes(image)
                self.assertEqual(delta_bytes(a, b, 4), written)

    def test_group_before_materialization(self):
        sample = [TAG+"deferred base=8192 emitted=1 grant=8",
                  "LIE_QWEN_MTP_BATCH_WITNESS sessions=2 target_rows=4",
                  TAG+"deferred base=8312 emitted=1 grant=8",
                  TAG+"materialized base=8313",
                  TAG+"deferred base=8318 emitted=1 grant=2"]
        self.assertEqual(markers(sample), [("deferred", 8193, 0), ("deferred", 8313, 1),
                                           ("materialized", 8313, 1), ("deferred", 8319, 1)])

    def test_reject_truncated_or_impossible_boundaries(self):
        for row in ["materialized", "deferred base=8191 emitted=1 grant=2",
                    "deferred base=8192 emitted=0 grant=2", "deferred base=8192 emitted=2 grant=2",
                    "deferred base=8319 emitted=1 grant=2", "deferred base=8318 emitted=1 grant=2?"]:
            with self.assertRaises(ValueError):
                markers([TAG+row])
