#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Precision-audit oracle and complete-scope rejection checks; CPU only."""
import importlib.util
from pathlib import Path
import struct
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('stack_audit', ROOT/'tools/qualification/audit-qwen-f32-stacks.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class PrecisionAudit(unittest.TestCase):
    def test_all_finite_half_values_roundtrip(self):
        words = np.arange(65536, dtype='<u2')
        words = words[(words & 0x7c00) != 0x7c00]
        values = words.view('<f2').astype('<f4')
        result = audit.inspect_chunk(values.tobytes())
        self.assertEqual(result['finite_exact'], 63488)
        self.assertEqual(result['finite_changed'], 0)
        self.assertEqual(result['half_subnormals'], 2046)
        self.assertEqual(result['input_zeros'], 2)

    def test_known_losses_and_ties(self):
        values = [1.0, 1 + 2**-11, 1 + 3*2**-11, 2**-25, -2**-25,
                  65520.0, -65520.0, 2**-24, -0.0]
        raw = struct.pack('<9f', *values)
        result = audit.inspect_chunk(raw)
        self.assertEqual(result['finite_changed'], 6)
        self.assertEqual(result['overflow_to_infinity'], 2)
        self.assertEqual(result['nonzero_to_zero'], 2)
        self.assertEqual(result['half_subnormals'], 1)
        self.assertEqual(result['examples'][0]['cpu_f16_bits'], '3c00')
        self.assertEqual(result['examples'][1]['cpu_f16_bits'], '3c02')

    def test_asymmetric_bit_patterns_and_specials(self):
        rng = np.random.default_rng(73021)
        words = rng.integers(0, 2**32, size=100000, dtype=np.uint32)
        words[:4] = [0x7fc01234, 0x7f800000, 0xff800000, 0x00000001]
        result = audit.inspect_chunk(words.astype('<u4').tobytes())
        self.assertGreaterEqual(result['nonfinite_inputs'], 3)
        self.assertGreater(result['finite_changed'], 90000)
        self.assertGreater(result['float_subnormals'], 0)

    def test_partial_word_refused(self):
        for raw in (b'', b'123', b'12345'):
            with self.assertRaises(ValueError):
                audit.inspect_chunk(raw)

    def test_bf16_representation_and_range(self):
        words = np.array([0x3f800000, 0x3f808000, 0x00010000, 0x80000000, 0x7f800000], dtype='<u4')
        result = audit.inspect_chunk(words.tobytes())
        self.assertEqual(result['bf16_finite_exact'], 3)
        self.assertEqual(result['bf16_finite_changed'], 1)
        self.assertEqual(result['min_abs_nonzero_input'], float(words[2:3].view('<f4')[0]))
        self.assertEqual(result['max_abs_input'], 1.00390625)

    def test_all_finite_bf16_values(self):
        words = np.arange(65536, dtype=np.uint32)
        words = words[(words & 0x7f80) != 0x7f80]
        f32_bits = np.left_shift(words, np.uint32(16)).astype('<u4')
        result = audit.inspect_chunk(f32_bits.tobytes())
        self.assertEqual(result['bf16_finite_exact'], 65280)
        self.assertEqual(result['bf16_finite_changed'], 0)
        self.assertGreater(result['overflow_to_infinity'], 0)
        self.assertGreater(result['nonzero_to_zero'], 0)

    @staticmethod
    def census():
        tensors, frozen, offset = [], [], 0
        for layer in range(48):
            for role, (shape, _) in audit.ROLES.items():
                if role.startswith('ssm_') and layer % 4 == 3:
                    continue
                name = f'blk.{layer}.{role}.weight'
                size = int(np.prod(shape)) * 4
                tensors.append({'name': name, 'ne': shape[:], 'type': 0, 'offset': offset})
                frozen.append({'name': name, 'shape': shape[:], 'bytes': size, 'offset': offset})
                offset += size
        return {'tensors': tensors}, {'tensors': frozen}

    def test_complete_census(self):
        metadata, plan = self.census()
        rows = audit.select_tensors(metadata, plan)
        self.assertEqual(len(rows), 168)
        self.assertEqual(sum(t['bytes'] for t in rows), 287539200)

    def test_missing_dtype_shape_and_offset_refused(self):
        for change in ('missing', 'dtype', 'shape', 'offset', 'duplicate'):
            metadata, plan = self.census()
            if change == 'missing':
                metadata['tensors'].pop()
            elif change == 'dtype':
                metadata['tensors'][0]['type'] = 1
            elif change == 'shape':
                metadata['tensors'][0]['ne'][0] -= 1
            elif change == 'offset':
                metadata['tensors'][0]['offset'] += 4
            else:
                plan['tensors'][-1] = plan['tensors'][0]
            with self.assertRaises(ValueError, msg=change):
                audit.select_tensors(metadata, plan)


if __name__ == '__main__':
    unittest.main()
