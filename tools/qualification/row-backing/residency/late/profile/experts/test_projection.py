# SPDX-License-Identifier: MIT
import io
import struct
import unittest

import numpy as np

from projection import measure, mxfp4, offsets, q4k, q8, scalar_row, weight


class Projection(unittest.TestCase):
    def test_affine_groups(self):
        scale = np.array([1, 2, 3, 4, 9, 26, 43, 60])
        minimum = np.array([10, 11, 12, 13, 49, 34, 19, 4])
        packed = bytes.fromhex("01 42 83 c4 ca 8b 4c 0d 19 2a 3b 4c")
        raw = struct.pack("<ee", .25, .125) + packed + bytes([0xd5]) * 128
        decoded, tile, offset = q4k(np.frombuffer(raw, dtype="u1"))
        expected = np.repeat(.25 * scale * ([5, 13] * 4) - .125 * minimum, 32)
        np.testing.assert_array_equal(decoded[0], expected)
        np.testing.assert_array_equal(tile[0], expected)
        np.testing.assert_array_equal(offset[0], .125 * minimum)
        np.testing.assert_array_equal(list(scalar_row(raw * 10, "gate", 0)), np.tile(expected, 10))

    def test_mxfp4(self):
        codes = bytes([i + 16 * (15 - i) for i in range(16)])
        raw = b"\x7e" + codes + b"\x80" + codes
        lo = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
        both = np.concatenate((lo, lo[::-1]))
        expected = np.array([both / 2, both * 2])
        np.testing.assert_array_equal(mxfp4(np.frombuffer(raw, dtype="u1")), expected)
        np.testing.assert_array_equal(list(scalar_row(raw * 10, "down", 0)), np.tile(expected.ravel(), 10))

    def test_q8_rounds_half_away_from_zero(self):
        x = np.zeros(64)
        x[:5] = [127, .5, -.5, 2.5, -2.5]
        for mmq in (True, False):
            np.testing.assert_array_equal(q8(x, mmq), np.array([127, 1, -1, 3, -3] + [0] * 59))

    def test_center_each_slot(self):
        rows = [({"down": np.array([1., 2.])}, {"down_test": np.array([v, v])}) for v in (1., -1.)]
        stats = measure(rows)["down_test"]
        self.assertAlmostEqual(stats["relative_l2"], np.sqrt(.4))
        self.assertEqual(stats["centered_relative_l2"], 0)
        rows[0][1]["down_test"][0] = np.inf
        with self.assertRaises(ValueError):
            measure(rows)

    def test_unverified_weights(self):
        with self.assertRaisesRegex(ValueError, "header"):
            offsets(io.BytesIO(b"GGUF"))
        for index in (-1, 512, 0):
            with self.assertRaises(ValueError):
                weight(io.BytesIO(bytes(870400)), 0, "down", index, "0" * 64)


if __name__ == "__main__":
    unittest.main()
