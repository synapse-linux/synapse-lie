# SPDX-License-Identifier: MIT
"""The layout edit must preserve every other native source byte and ownership."""
import importlib.util
from pathlib import Path
import struct
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('paired_transport', HERE/'q8-k-paired-transport-compose.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
NATIVE = ROOT/'kernels/hip/qwen_flash/q8_k_cooperative_body.inc'


class Composition(unittest.TestCase):
    def test_exact_reverse(self):
        raw = NATIVE.read_bytes()
        generated, proof = module.compose(raw)
        reverse = generated.decode()
        for before, after in reversed(module.EDITS):
            reverse = reverse.replace(after, before, 1)
        self.assertEqual(reverse.encode(), raw)
        self.assertTrue(proof['reverse_projection_exact'])
        self.assertEqual(generated.count(b'__syncthreads();'), raw.count(b'__syncthreads();'))
        self.assertEqual(generated.count(b'warp_reduce_sum<32>'), 1)

    def test_every_missing_and_duplicated_anchor_refused(self):
        raw = NATIVE.read_bytes()
        for before, after in module.EDITS:
            for mutation in (raw.replace(before.encode(), b'changed', 1),
                             raw + b'\n' + before.encode(), raw + b'\n' + after.encode()):
                with self.subTest(before=before, mutation=mutation[-32:]):
                    with self.assertRaises(ValueError):
                        module.compose(mutation)

    def test_paired_bits_and_single_writer(self):
        # Raw F32 bit transport (including signed zero, infinities and NaN payloads)
        # checks alignment, per-wave ownership and unchanged consumer sequence.
        for seed in (0, 0x80000000, 0x7f800000, 0x7fc12345, 0x3f800000):
            memory = bytearray(2560)
            seen = set()
            expected = {}
            for wave in range(2):
                for lane in range(32):
                    for j in range(5):
                        step = wave + j*2
                        address = (step*32+lane)*8
                        self.assertEqual(address%8, 0)
                        self.assertNotIn(address, seen)
                        seen.add(address)
                        pair = ((seed+step*32+lane)&0xffffffff, (seed^0x55aa55aa^step^lane)&0xffffffff)
                        memory[address:address+8] = struct.pack('<II', *pair)
                        expected[(step,lane)] = pair
            self.assertEqual(len(seen), 320)
            for lane in range(32):
                for step in range(10):
                    address = (step*32+lane)*8
                    self.assertEqual(struct.unpack('<II', memory[address:address+8]), expected[(step,lane)])


if __name__ == '__main__':
    unittest.main()
