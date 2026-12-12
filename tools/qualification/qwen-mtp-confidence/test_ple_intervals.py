# SPDX-License-Identifier: MIT
"""Host fixtures for overlapping reads and GPU marker accounting."""
import csv
from pathlib import Path
import tempfile
import unittest

from ple_intervals import attention_signature, comparison, io_deltas, kernel_stats, measure, profile, union_ns
from seed_peers.c8_attention import ANCHOR, insert_probe


class C8Attention(unittest.TestCase):
    @staticmethod
    def series():
        return {key: dict(automatic_f32=key in "bceh", splits=[], per_user=[dict(calls=83)],
                          decode_partition=dict(widths=[1, 2, 8], calls_before=2),
                          prefill_ns=90 if key in "bceh" else 100, decode_ns=50)
                for key in "abcdefgh"}

    def test_orders_require_faster_prefill_and_protected_decode(self):
        data = self.series()
        data["b"]["prefill_ns"] = 70
        result = comparison(data)
        self.assertTrue(result["follow_up"])
        self.assertAlmostEqual(result["orders"]["ABBA"]["pp"]["gain"], 0.25)
        data["h"]["decode_ns"] = 51
        self.assertFalse(comparison(data)["follow_up"])
        data["g"]["decode_ns"] = 51
        self.assertTrue(comparison(data)["follow_up"])
        data["f"]["prefill_ns"] = 125
        # 225 / 180 - 1 equals the 125 / 100 - 1 spread exactly.
        self.assertFalse(comparison(data)["orders"]["BAAB"]["pp"]["passed"])

    def test_cannot_mix_timing_and_profiling_or_change_generation(self):
        data = self.series()
        with self.assertRaisesRegex(ValueError, "missing order"):
            comparison({k: data[k] for k in "abcd"})
        for field, value in (("stages", {}), ("automatic_f32", False), ("splits", [1]),
                             ("decode_partition", dict(widths=[1, 3, 8], calls_before=2)),
                             ("per_user", []), ("decode_ns", 0)):
            data = self.series()
            data["h"][field] = value
            with self.assertRaises(ValueError):
                comparison(data)

    def test_requires_exactly_one_insertion(self):
        edited = insert_probe(ANCHOR)
        self.assertIn("MtpF32Prefill::kAutomatic", edited)
        self.assertNotIn("kDiagnostic", edited)
        self.assertTrue(edited.endswith(ANCHOR))
        for invalid in ("", ANCHOR * 2, edited):
            with self.assertRaises(ValueError):
                insert_probe(invalid)

    def test_per_prompt_dispatch_evidence(self):
        original = [["lie::AttentionKernel(float*)"]] * 12
        candidate = [["lie::AttentionScalarHeadTriple(float*)"]] * 12
        body = [["lie::Other()", "128"]]
        result = attention_signature(original + body, False)
        self.assertEqual(result, attention_signature(candidate + body, True))
        self.assertNotEqual(result, attention_signature(candidate + [["lie::Other()", "64"]], True))
        for bad in (original, candidate[:-1], candidate + original, candidate + candidate):
            with self.assertRaisesRegex(ValueError, "wrong attention"):
                attention_signature(bad, True)


class ReadIntervals(unittest.TestCase):
    def setUp(self):
        self.row = [0, 1, 32768, 5242880, 10, 70, 20, 40, 45, 80, 90, 101]
        self.chunk = dict(offset_ns=9, ns=85, user=0)

    def decode(self):
        return measure(self.row, 0, self.chunk, 10)

    def test_only_wait_after_consumer_entry(self):
        data = self.decode()
        self.assertEqual((data['reader_ns'], data['wait_ns'], data['pending_ns']), (60, 35, 25))
        self.assertEqual((data['nonwait_ns'], data['stage_other_ns']), (50, 15))

    def test_ready_on_entry(self):
        self.row[5] = 30
        self.assertEqual(self.decode()['pending_ns'], 0)
        self.row[8:10] = [0, 0]
        self.assertEqual((self.decode()['wait_ns'], self.decode()['stage_other_ns']), (0, 50))

    def test_reject_late_or_missing_wait(self):
        self.row[8:10] = [0, 0]
        with self.assertRaisesRegex(ValueError, 'missing wait'):
            self.decode()
        self.row[8:10] = [45, 65]
        with self.assertRaisesRegex(ValueError, 'impossible read'):
            self.decode()

    def test_wrong_owner_and_shape(self):
        for i in [0, 1, 2, 3]:
            self.row[i] += 1
            with self.assertRaisesRegex(ValueError, 'shape'):
                self.decode()
            self.row[i] -= 1

    def test_union_clips_parallel_dispatches(self):
        self.assertEqual(union_ns([(6, 12), (1, 5), (2, 4), (7, 9)], 3, 10), 6)
        self.assertEqual(union_ns([(1, 5)], 7, 6), 0)

    def test_marker_epoch_and_uncertainty(self):
        data = kernel_stats((1000, 1083), [(1024, 1030, "x"), (1059, 1070, "y")], self.decode())
        self.assertEqual(data['kernel_union_ns'], 17)
        self.assertEqual(data['wait_kernel_min_ns'], 4)
        self.assertEqual(data['wait_kernel_max_ns'], 8)
        with self.assertRaisesRegex(ValueError, 'marker clocks'):
            kernel_stats((1000, 1080), [(1024, 1030, "x")], self.decode())
        with self.assertRaisesRegex(ValueError, 'outside marker'):
            kernel_stats((1000, 1083), [(1059, 1090, "y")], self.decode())

    def test_io_sample_order_and_storage_reads(self):
        rows = [[i, i+1, 100*i, 2*i, 0, 100*i+99, 2*i+1, 0] for i in range(8)]
        rows[7][-1] = 4096
        out = io_deltas(rows)
        self.assertEqual(out[0], dict(rchar=99, syscr=1, read_bytes=0))
        self.assertEqual(out[-1]["read_bytes"], 4096)
        with self.assertRaisesRegex(ValueError, "missing I/O"):
            io_deltas(rows[:7])
        rows[7][2] = 100
        with self.assertRaisesRegex(ValueError, "counter regression"):
            io_deltas(rows)

    def test_full_trace_retains_late_waits_and_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            markers = root/"test_marker_api_trace.csv"
            kernels = root/"test_kernel_trace.csv"
            clocks = ["Start_Timestamp", "End_Timestamp"]
            shape = [kind+"_Size_"+axis for kind in ("Grid", "Workgroup") for axis in "XYZ"]
            with markers.open("w") as a, kernels.open("w") as b:
                marker, dispatch = csv.writer(a), csv.writer(b)
                marker.writerow(clocks+["Function"])
                dispatch.writerow(clocks+["Dispatch_Id", "Kernel_Name"]+shape)
                for i in range(8):
                    start = i*1000
                    marker.writerow([start, start+83, "lie.c8.prefill"])
                    dispatch.writerow([start+20, start+(30 if i == 7 else 61), i, "gpu",
                                       512 if i == 7 else 256, 1, 1, 64, 1, 1])
            chunks = [self.decode() for _ in range(8)]
            profile(root, "test", chunks, full=True)
            profiles = [c["profile"] for c in chunks]
            self.assertEqual(profiles[0]["wait_outside_min_ns"], 0)
            self.assertEqual(profiles[7]["wait_outside_min_ns"], 30)
            self.assertNotEqual(profiles[0]["dispatch_sha256"], profiles[7]["dispatch_sha256"])
            with self.assertRaisesRegex(ValueError, "ranges"):
                profile(root, "test", chunks)
            with kernels.open("a") as b:
                csv.writer(b).writerow([7085, 7095, 8, "stray", 1, 1, 1, 1, 1, 1])
            with self.assertRaisesRegex(ValueError, "unassigned kernel"):
                profile(root, "test", chunks, full=True)
