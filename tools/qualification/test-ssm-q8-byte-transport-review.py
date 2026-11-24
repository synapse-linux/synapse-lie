# SPDX-License-Identifier: MIT
"""Raw transport reader must reject scale/code, guard, framing and alignment errors."""
import importlib.util
import io
from pathlib import Path
import struct
import unittest

spec=importlib.util.spec_from_file_location('q8_transport_reader',Path(__file__).with_name('review-ssm-q8-byte-transport.py'))
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)

class ByteTransportReader(unittest.TestCase):
    def test_every_byte_class_and_frame_is_discriminating(self):
        payload=bytes(range(68));array=bytes([0xa5])*64+payload+bytes([0xa5])*64
        def records():
            return b''.join(struct.pack('<8I',0x51524238,1,p,a,len(payload),64,len(array),0)+array
                for p in (0,2) for a in (0,1))
        good=records();self.assertEqual(len(reader.check_archive(io.BytesIO(good),payload,(0,2))),4)
        stride=32+len(array)
        for at in [*range(32),32,32+63,32+64,32+65,32+66,32+81,32+82,32+97,32+131,32+132,stride*3+31]:
            bad=bytearray(good);bad[at]^=1
            with self.subTest(at=at),self.assertRaises(AssertionError):
                reader.check_archive(io.BytesIO(bad),payload,(0,2))
        for bad in (good[:-1],good+b'\0',good[stride:],good[:stride]+good[:stride]+good[2*stride:]):
            with self.assertRaises(AssertionError):reader.check_archive(io.BytesIO(bad),payload,(0,2))

if __name__=='__main__':unittest.main()
