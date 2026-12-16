# SPDX-License-Identifier: MIT
import unittest

import c8_decode_work as work


def block(width, *names):
    return [(1, "EmbedKernel", 256 * width, 3, 0, "0")] + [
        (i, name, grid, 7, i*10, "0")
        for i, (name, grid) in enumerate(names, 2)]


class C8DecodeWork(unittest.TestCase):
    def test_partial_target_with_one_rejection(self):
        rows = block(3, ("PleInjectKernel", 256),
                     *[("Q2DownRowsKernel", 32)]*48,
                     *[("RestoreGdnStateKernel", 786432)]*36)
        part = work.segment(rows)
        self.assertEqual((part["kind"], part["width"], part["rejected"]), ("target", 3, 1))
        self.assertEqual(part["ns"]["Rollback"], 36*7)
        self.assertEqual(part["ns"]["Q2 down"], 48*7)
        self.assertEqual(sum(part["ns"].values()), 3+85*7)
        for bad in (rows[:-1], rows[:49], rows+[("extra", "UnknownKernel", 32, 1, 0, "0")]):
            with self.assertRaises(ValueError):
                work.segment(bad)

    def test_mixed_head_charges_dense_once(self):
        rows = block(4, ("MtpHiddenVec4Kernel", 32), ("MtpAddEmbeddingVec4Kernel", 32),
                     ("mul_mat_vec_q8", 248320*32), ("GatherDraftLogitsKernel", 256),
                     ("ArgmaxPartialKernel", 256), ("ArgmaxFinishKernel", 256),
                     ("ArgmaxPartialKernel", 256), ("ArgmaxFinishKernel", 256),
                     ("RemapDraftIdsKernel", 256))
        part = work.segment(rows)
        self.assertEqual((part["kind"], part["head"], part["gathered"]), ("draft", "mixed", 1))
        self.assertEqual(part["ns"]["Draft full head"], 7)
        self.assertEqual(sum(part["ns"].values()), 3+9*7)
        for bad in (rows[:-1], rows[:-2], rows[:3]+rows[4:], rows[0:1]+rows[2:],
                    rows + [rows[3]], rows + [("x", "PleInjectKernel", 32, 1, 0, "0")]):
            with self.assertRaises(ValueError):
                work.segment(bad)

    def test_grid_size_alone_does_not_identify_draft_head(self):
        rows = block(8, ("PleInjectKernel", 256), ("mul_mat_vec_q8", 248320*32),
                     *[("Q2DownRowsKernel", 32)]*48)
        part = work.segment(rows)
        self.assertEqual(part["ns"]["Q8 projection"], 7)
        self.assertNotIn("Draft full head", part["ns"])
        with self.assertRaises(ValueError):
            work.segment([(1, "EmbedKernel", 257, 3, 0, "0")]+rows[1:])

    def test_equal_output_is_distinct_from_verified_positions(self):
        target = block(16, ("PleInjectKernel", 256), *[("Q2DownRowsKernel", 32)]*96)
        rejected = target + [(0, "RestoreGdnStateKernel", 786432, 7, 0, "0")]*36
        one = block(1, ("PleInjectKernel", 256), *[("Q2DownRowsKernel", 32)]*48)
        rows = block(2048)*32 + target*63 + rejected + one
        sample = dict(decode_batches=64, decode_batch_rows=512, decode_single_calls=1,
                      output_tokens=1024)
        trial = dict(drafted=512, accepted=511)
        result = work.split(rows, sample, trial)
        self.assertEqual(result["counts"]["positions"], 1025)
        self.assertEqual(result["counts"]["rejected"], 1)
        self.assertEqual(result["counts"]["narrow_ns"], sum(r[3] for r in one))
        for field in sample:
            with self.assertRaises(ValueError):
                work.split(rows, dict(sample, **{field: sample[field]+1}), trial)
        with self.assertRaises(ValueError):
            work.split(rows, sample, dict(trial, accepted=512))
