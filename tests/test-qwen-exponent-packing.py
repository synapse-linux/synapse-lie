#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent scalar/vector byte-codec checks; no GPU or model forward."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('exponent_audit', ROOT/'tools/qualification/audit-qwen-exponent-packing.py')
codec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(codec)


class ExponentPacking(unittest.TestCase):
    def compare(self, words, n, fraction_bits):
        seen = []
        for indices, encoded in codec.packed_groups(words, n, fraction_bits):
            decoded = codec.decode_group(encoded, n, fraction_bits)
            np.testing.assert_array_equal(decoded, words.reshape(-1, n)[indices])
            for i, block_index in enumerate(indices):
                original = [int(x) for x in words[block_index*n:(block_index+1)*n]]
                payload = encoded[i].tobytes()
                self.assertEqual(payload, codec.encode_block(original, fraction_bits))
                self.assertEqual(codec.decode_block(payload, n, fraction_bits), original)
                seen.append(int(block_index))
        self.assertEqual(sorted(seen), list(range(len(words)//n)))

    def test_known_bytes_and_order(self):
        words = [0x3f800000, 0xbf000000, 0x40000000]
        payload = bytes([126, 2, 0, 128, 0, 0x21])
        self.assertEqual(codec.encode_block(words, 7), payload)
        self.assertEqual(codec.decode_block(payload, 3, 7), words)

    def test_every_bf16_word_including_special_payloads(self):
        words = np.arange(65536, dtype=np.uint32) << 16
        self.compare(words, 128, 7)

    def test_full_f32_random_words_and_specials(self):
        words = np.random.default_rng(20261021).integers(0, 2**32, 8192, dtype=np.uint32)
        words[:8] = [0, 0x80000000, 1, 0x7fffff, 0x800000, 0x7f800000, 0xff800000, 0x7fa01234]
        for n in codec.BLOCK_SIZES:
            self.compare(words, n, 23)

    def test_all_delta_widths_and_packed_bit_boundaries(self):
        for width in range(9):
            spread = 0 if width == 0 else 1 << (width - 1)
            exponents = np.arange(256, dtype=np.uint32) % (spread + 1)
            words = (exponents << 23) | ((np.arange(256, dtype=np.uint32) % 128) << 16)
            self.compare(words, 256, 7)
            self.assertEqual(codec.encode_block(words, 7)[1], width)

    def test_partial_tail_and_signed_zero(self):
        words = [0x80000000, 0, 0x3f800000, 0x3f800001, 0x7fc01234, 0xffa54321]
        for n in range(1, len(words) + 1):
            self.assertEqual(codec.decode_block(codec.encode_block(words[:n]), n), words[:n])

    def test_no_silent_fraction_loss(self):
        for word in (0x3f800001, 0x7f800001, 1):
            with self.assertRaises(ValueError):
                codec.encode_block([word], 7)
            with self.assertRaises(ValueError):
                list(codec.packed_groups(np.full(32, word, dtype=np.uint32), 32))

    def test_corruption_refused_or_detected(self):
        words = [0x3f800000, 0xbf000000, 0x40000000]
        payload = codec.encode_block(words, 7)
        for invalid in (payload[:-1], payload+b'\0', bytes([126, 9])+payload[2:], payload[:-1]+b'\xe1'):
            with self.assertRaises(ValueError):
                codec.decode_block(invalid, 3, 7)
        corrupted = bytearray(payload)
        corrupted[2] ^= 1
        self.assertNotEqual(codec.decode_block(corrupted, 3, 7), words)
        with self.assertRaises(ValueError):
            codec.decode_block(bytes([255, 1, 0, 1]), 1, 7)
        encoded = np.tile(np.frombuffer(codec.encode_block([0]*32, 7), dtype=np.uint8), (2, 1))
        encoded[1, 1] = 1
        with self.assertRaises(ValueError):
            codec.decode_group(encoded, 32)

    def test_address_table_and_alignment_accounted(self):
        audit = codec.ExponentAudit()
        words = np.full(256, 0x3f800000, dtype='<u4')
        tensor = {'name': 'example', 'role': 'router'}
        audit(tensor, words.tobytes(), 0)
        report = audit.report()
        small = report['totals']['blocks']['32']
        self.assertEqual(small['blocks'], 8)
        self.assertEqual(small['packed_bytes'], 8 * 34)
        self.assertEqual(small['offset_table_bytes'], 4 * 9)
        self.assertEqual(small['aligned16_addressable_bytes'], 8*48 + 4*9 + 16)
        self.assertEqual(small['roundtrip_mismatched_words'], 0)
        with self.assertRaises(ValueError):
            audit(tensor, words.tobytes(), 0)  # Repeated/out-of-order payload.


if __name__ == '__main__':
    unittest.main()
