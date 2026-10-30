# SPDX-License-Identifier: MIT
"""Independent known bytes and deliberate packet defects, no GPU/model work."""
import importlib.util
from pathlib import Path
import struct
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location('q8_raw',Path(__file__).with_name('review-q8-ar-weight-raw.py'))
raw=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw)

class RawTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=13312;cls.base=34
        cls.source=bytearray(cls.m*80*34+128)
        end=cls.m*80*34-34
        for offset,scale,codes in [(0,0x7e55,bytes(range(1,33))),
            (544,0x8001,bytes.fromhex('4433221188776655')+bytes(24)),
            (end,0xffff,bytes(24)+bytes.fromhex('efcdab8967452301'))]:
            struct.pack_into('<H',cls.source,cls.base+offset,scale)
            cls.source[cls.base+offset+2:cls.base+offset+34]=codes
        cls.indices=np.array([0,1,5,raw.COUNT-1],dtype=np.uint64)
        cls.good=np.array([[0,0x7e55,0x04030201,0x08070605],
            [544,0x8001,0x11223344,0x55667788],
            [0,0x7e55,0x0c0b0a09,0x100f0e0d],
            [end,0xffff,0x89abcdef,0x01234567]],dtype=np.uint32)
    def test_known_original_bytes(self):
        actual=raw.check_packets(self.source,self.m,self.base,self.good,self.indices)
        self.assertEqual(actual.tolist(),[0x7e55,0x8001,0x7e55,0xffff])
    def test_each_field_bit_flip_refuses(self):
        for field in range(4):
            with self.subTest(field=field):
                bad=self.good.copy();bad[-1,field]^=1
                with self.assertRaises(AssertionError):raw.check_packets(self.source,self.m,self.base,bad,self.indices)
    def test_index_scope_refuses(self):
        for indices in ([0,1,5,raw.COUNT],[0,1,1,raw.COUNT-1]):
            with self.assertRaises(AssertionError):raw.check_packets(self.source,self.m,self.base,self.good,indices)
    def test_span_base_and_shape_refuse(self):
        for m,base,data in [(13311,self.base,self.source),(self.m,33,self.source),(self.m,self.base,self.source[:-1])]:
            with self.assertRaises(AssertionError):raw.check_packets(data,m,base,self.good,self.indices)

if __name__=='__main__':unittest.main()
