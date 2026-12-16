# SPDX-License-Identifier: MIT
"""Regression cases for the G01 native prefill evidence replay."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from c1_attention import CANDIDATE, CONTROL, archived_report, fixture, leaf, matched


class AttentionReplay(unittest.TestCase):
    def test_bad_archive_rejected_before_extraction(self):
        with TemporaryDirectory() as tmp, patch("c1_attention.subprocess.run") as extract:
            path = Path(tmp)/"halo-qwen-first2k-historic-recheck-20261205-r1.tar.zst"
            path.write_bytes(b"wrong source")
            with patch("c1_attention.shutil.disk_usage") as disk:
                disk.return_value.free = 2 << 30
                with self.assertRaisesRegex(ValueError, "archive digest mismatch"):
                    archived_report(Path(tmp))
                disk.return_value.free -= 1
                with self.assertRaisesRegex(ValueError, "insufficient temporary space"):
                    archived_report(Path(tmp))
            extract.assert_not_called()

    def setUp(self):
        self.gate = dict(median_pp_gain_pct=0.1, improving_pairs=3, max_tg_loss_pct=2)
        self.ids = list(range(128))
        self.job = dict(output_ids=self.ids, mtp_drafted_tokens=78, mtp_accepted_tokens=57,
                        decode_calls=71, checkpoint_prefill_ns=1000, checkpoint_decode_ns=2000)
        self.control = [self.job] * 4
        self.candidate = [dict(self.job, checkpoint_prefill_ns=995) for _ in range(4)]

    def test_gate_includes_worst_generation_pair(self):
        self.assertTrue(matched(self.control, self.candidate, self.ids, self.gate)["timing_pass"])
        self.candidate[0]["checkpoint_decode_ns"] = 2100
        result = matched(self.control, self.candidate, self.ids, self.gate)
        self.assertEqual(result["tg"]["median_pct"], 0)
        self.assertFalse(result["timing_pass"])

    def test_ar_requires_zero_drafts_and_one_call_per_output(self):
        for drafted, accepted, calls in ((0, 0, 128), (2, 1, 127), (0, 0, 127), (0, 1, 128)):
            job = dict(self.job, mtp_drafted_tokens=drafted, mtp_accepted_tokens=accepted,
                       decode_calls=calls)
            groups = ([job] * 4, [job] * 4, self.ids, self.gate)
            if (drafted, accepted, calls) == (0, 0, 128):
                self.assertFalse(matched(*groups, mode="ar")["timing_pass"])
                with self.assertRaisesRegex(ValueError, "speculation"):
                    matched(*groups)
            else:
                with self.assertRaisesRegex(ValueError, "speculation"):
                    matched(*groups, mode="ar")

    def test_omitted_pair(self):
        with self.assertRaisesRegex(ValueError, "incomplete pairs"):
            matched(self.control[1:], self.candidate[1:], self.ids, self.gate)

    def test_token_and_speculation_drift(self):
        for key, value in (("output_ids", self.ids[::-1]), ("decode_calls", 72),
                           ("mtp_accepted_tokens", 56), ("mtp_drafted_tokens", 77)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "drift"):
                changed = dict(self.candidate[0], **{key: value})
                matched(self.control, [changed] + self.candidate[1:], self.ids, self.gate)

    def test_hip_event_order_and_negative_control(self):
        rows = [dict(pattern=i, rows=2048, words=12582912, differences=0) for i in range(3)]
        rows.insert(1, dict(negative_control="one_bit_corruption", detected=True))
        rows.append(dict(abba_ms=[10, 9, 9, 10] * 4))
        self.assertEqual(fixture(rows)["improving_pairs"], 8)
        rows[1]["detected"] = False
        with self.assertRaisesRegex(ValueError, "negative control"):
            fixture(rows)
        rows[1]["detected"] = True
        rows[3]["differences"] = 1
        with self.assertRaisesRegex(ValueError, "numerical mismatch"):
            fixture(rows)

    def test_wrong_leaf_and_grid(self):
        def sample(path, kernel, width):
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Kernel_Name", "Start_Timestamp", "End_Timestamp",
                                 "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z",
                                 "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z",
                                 "Agent_Id", "Queue_Id", "Stream_Id", "Dispatch_Id"])
                writer.writerow(["::EmbedKernel()", 1, 2, 2048*256, 1, 1, 256, 1, 1, 1, 3, 18, 1])
                for i in range(12):
                    writer.writerow([f"::{kernel}()", 2+i, 3+i, width, 2048, 1, 256, 1, 1, 1, 3, 18, i+2])
                writer.writerow(["::EmbedKernel()", 14, 15, 256, 1, 1, 256, 1, 1, 1, 3, 18, 14])

        with TemporaryDirectory() as temp:
            path = Path(temp) / "trace.csv"
            sample(path, "AttentionScalarHeadQuadScatterAr", 1536)
            self.assertEqual(leaf(path, "AttentionScalarHeadQuadScatterAr",
                                  "AttentionScalarHeadQuadScatter")[0], 12)
            sample(path, CONTROL, 1536)
            self.assertEqual(leaf(path, CONTROL, CANDIDATE)[0], 12)
            with self.assertRaisesRegex(ValueError, "other arm"):
                leaf(path, CANDIDATE, CONTROL)
            lines = path.read_text().splitlines()
            # Simulate the CSV writer flushing an earlier launch after the decode boundary.
            lines[-1], lines[-2] = lines[-2], lines[-1]
            path.write_text("\n".join(lines))
            self.assertEqual(leaf(path, CONTROL, CANDIDATE)[0], 12)
            lines[-1] = lines[-1].rsplit(",", 1)[0] + ",14"
            path.write_text("\n".join(lines))
            with self.assertRaisesRegex(ValueError, "dispatch order"):
                leaf(path, CONTROL, CANDIDATE)
            lines[-1] = lines[-1].rsplit(",", 2)[0] + ",19,13"
            path.write_text("\n".join(lines))
            with self.assertRaisesRegex(ValueError, "multi-stream"):
                leaf(path, CONTROL, CANDIDATE)
            sample(path, CONTROL, 768)
            with self.assertRaisesRegex(ValueError, "shape"):
                leaf(path, CONTROL, CANDIDATE)
            sample(path, "AttentionScalarHeadTriple", 2048)
            with self.assertRaisesRegex(ValueError, "shape"):
                leaf(path, "AttentionScalarHeadTriple", CONTROL)
            self.assertEqual(leaf(path, "AttentionScalarHeadTriple", CONTROL, grid_x=2048)[0], 12)
