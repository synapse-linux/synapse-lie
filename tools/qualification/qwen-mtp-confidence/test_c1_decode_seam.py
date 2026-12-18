# SPDX-License-Identifier: MIT
import unittest
from c1_decode_seam import check_chunks


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [f"G01_CHUNK {n} 0" for n in range(512,2049,512)]
        self.target = self.chunks + ["G01_HC 0 0 0 135 248320 digest"]
        self.draft = ["G01_DRAFT 0 1 4"]

    def test_one_and_four(self):
        self.assertEqual(check_chunks(self.target, "ar", 512), 0)
        self.assertEqual(check_chunks(self.target[-2:] + self.draft, "mtp", 2048), 1)
        self.assertEqual(check_chunks(self.target + self.draft, "mtp", 512), 1)

    def test_between_chunks_or_before_capture(self):
        for i in range(len(self.target)):
            with self.subTest(i=i), self.assertRaises(ValueError):
                check_chunks(self.target[:i] + self.draft + self.target[i:], "mtp", 512)

    def test_missing_control_or_invalid_status(self):
        for trace in (self.target, self.target[1:] + self.draft,
                      self.target + ["G01_DRAFT 1 1 4"],
                      self.target + ["G01_DRAFT 0 0 4"],
                      ["G01_CHUNK 512 2"] + self.target[1:] + self.draft):
            with self.assertRaises(ValueError):
                check_chunks(trace, "mtp", 512)
        with self.assertRaises(ValueError):
            check_chunks(self.target + self.draft, "ar", 512)

    def test_cross_chunk_report_preserves_same_decoder_drift(self):
        from c1_decode_seam import compare_lengths
        whole = ([1] * 128, [dict(name="panel", observed_route_mask="0x1")])
        split = ([1] * 68 + [2] * 60, [dict(name="panel", observed_route_mask="0x0")])
        self.assertEqual(compare_lengths(whole, split),
                         dict(first_difference=69, differences=60, changed_masks=["panel"]))
        self.assertIsNone(compare_lengths(whole, whole)["first_difference"])
        with self.assertRaises(ValueError):
            compare_lengths(whole, ([1] * 127, split[1]))

    def test_archived_predecode_drift(self):
        from c1_decode_seam import check_chunk_state
        before = {(role, layer): ((1,), "a") for role in (5, 6)
                  for layer in range(48) if (layer + 1) % 4}
        before.update({(role, 0): ((1,), "a") for role in (1, 2, 8)})
        after = {key: ((1,), "b") if key[1] or key == (2, 0) else v
                 for key, v in before.items()}
        check_chunk_state(before, after)
        for key in ((1, 0), (8, 0), (2, 0), (5, 0), (6, 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                digest = "a" if after[key][1] == "b" else "b"
                check_chunk_state(before, {**after, key: ((1,), digest)})
        with self.assertRaises(ValueError):
            check_chunk_state(before, {**after, (5, 1): ((2,), "b")})
        for parts in (before, after):
            del parts[6, 46]
        with self.assertRaises(ValueError):
            check_chunk_state(before, after)
