# SPDX-License-Identifier: MIT
import math
import struct
import unittest
from sqlite_indexer_membership import native_dot_check, native_selection, reference_selection


class MembershipTests(unittest.TestCase):
    def test_native_word_boundaries_and_equal_scores(self):
        values = struct.pack('<1342f', *([1.0] * 1342))
        words = [0xffffffff] * 16 + [0] * 26
        _, selected, review = native_selection(values, struct.pack('<42I', *words))
        self.assertEqual(selected, set(range(512)))
        self.assertEqual(review, dict(selected=512, missing=[], unexpected=[]))
        words[0] ^= 1
        words[16] |= 1
        _, _, review = native_selection(values, struct.pack('<42I', *words))
        self.assertEqual(review, dict(selected=512, missing=[0], unexpected=[512]))
        words[-1] |= 1 << 30
        with self.assertRaises(ValueError):
            native_selection(values, struct.pack('<42I', *words))

    def test_reference_masks_and_padding(self):
        scores = [2.0] * 5368 + [-math.inf] * 8
        full = bytes([1])*2048 + bytes(3328)
        extra = bytes([1])*2051 + bytes(3325)
        ranked, visible, kept = reference_selection(scores, extra, full)
        self.assertEqual(ranked, list(range(1342)))
        self.assertEqual(visible-kept, {2048,2049,2050})
        with self.assertRaises(ValueError):
            reference_selection(scores, extra, full[:-1]+b'\1')
        scores[3] = 3
        with self.assertRaises(ValueError):
            reference_selection(scores, extra, full)

    def test_four_heads_relu_binary16_and_f32_tree(self):
        q = [0.0]*512
        for h, val in enumerate([1.0, -2.0, 3.0, -4.0]):
            q[h*128] = val
        inputs = struct.pack('<512f', *q)
        keys = b''.join(struct.pack('<128e', v, *([0.0]*127)) for v in [2, -1])
        expected = dict(blocks=2, differing_scores=0, max_abs=0)
        self.assertEqual(native_dot_check(inputs, keys, [8,6]), expected)
        self.assertEqual(native_dot_check(inputs, keys, [8,7])['max_abs'], 1)
        # Lane 0 loses the unit at large magnitude before cancellation with lane 16.
        q = [0.0]*512
        q[0], q[32], q[16] = 2**24, 1.0, -(2**24)
        key = struct.pack('<128e', *([1.0]*128))
        self.assertEqual(native_dot_check(struct.pack('<512f', *q),key,[0])['differing_scores'],0)
        with self.assertRaises(ValueError):
            native_dot_check(inputs, keys, [math.nan,6])


if __name__ == '__main__':
    unittest.main()
