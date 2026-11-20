# SPDX-License-Identifier: MIT
import math
import struct
import unittest
from final_head_shadow import mix, output_row, q8_input, sigmoid

class FinalHeadTest(unittest.TestCase):
    def test_streams_have_separate_norms_and_are_averaged(self):
        actual=mix([2,0,0,4],[3,1,1,2],[0]*4,[4,1,2,3],2,2,1.)
        self.assertAlmostEqual(actual[0],1.5/math.sqrt(3))
        self.assertAlmostEqual(actual[1],2/3)

    def test_gate_uses_scaled_down_projection_and_silu(self):
        actual=mix([1,2],[1,1],[2,-1],[0,2],1,2,0.)
        self.assertAlmostEqual(actual[0],(.5+sigmoid(2*.5*sigmoid(.5)))/2)

    def test_zero_and_signed_q8_blocks(self):
        values=[0.]*32+[127.,-127.]+[1.]*30
        self.assertEqual(q8_input(values),values)
        self.assertEqual(output_row(struct.pack('<e32b',.5,*range(-16,16))),[.5*i for i in range(-16,16)])
        with self.assertRaises(ValueError):q8_input(values[1:])

if __name__=='__main__':unittest.main()
