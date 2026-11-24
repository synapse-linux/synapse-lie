# SPDX-License-Identifier: MIT
"""Encoded Q2 FP64 oracle from the retained R174 reviewer; bulk bit checks."""
import math
import struct
import numpy as np
M = 2560
K = 640

def chunk_check(a, b, offset, slots, total, start, zero=False):
    assert len(a) == len(b) == min(16384, total * 2 - offset), 'Short array'
    assert a == b, 'Full output mismatch'
    for low, high in [(0, start * 2), ((start + slots * M) * 2, total * 2)]:
        lo, hi = max(low, offset), min(high, offset + len(a))
        if hi > lo:
            assert a[lo-offset:hi-offset] == b'\x7f' * (hi-lo), 'Guard/inactive write'
    lo = max(start * 2, offset) - offset
    hi = min((start + slots * M) * 2, offset + len(a)) - offset
    if hi <= lo:
        return 0
    values = np.frombuffer(a[lo:hi], dtype='<u2')
    assert not np.any(values == 0x7f7f) and not np.any((values & 0x7c00) == 0x7c00), 'Unwritten/nonfinite output'
    if zero:
        assert not np.any(values & 0x7fff), 'Nonzero output in independent zero-input case'
    return int(np.max(values & 0x7fff))

def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def f16(x):return struct.unpack('<e',struct.pack('<e',x))[0]
def bits16(x):return struct.unpack('<e',struct.pack('<H',x))[0]
def witness_check(w):
 weights=bytes(w['weights']);inputs=w['input_bits']
 assert len(weights)==252 and len(inputs)==K and math.isfinite(w['inverse'])
 terms=[]
 for i,xb in enumerate(inputs):
  sb=i//256;local=i%256;off=sb*84
  d,mn=struct.unpack_from('<2e',weights,off+80);sm=weights[off+local//16]
  scale=f32(d*(sm&15));bias=f32(-mn*(sm>>4))
  q=(weights[off+16+(local//128)*32+local%32]>>(2*((local%128)//32)))&3
  val=f16(f32(float(q)*scale+bias));x=bits16(xb)
  assert math.isfinite(val) and math.isfinite(x)
  terms.append(val*x)
 expected=math.fsum(terms)*w['inverse'];actual=bits16(w['output_bits'])
 bound=1e-3*math.fsum(abs(x) for x in terms)*abs(w['inverse'])+1e-7
 assert math.isfinite(actual) and abs(actual-expected)<=bound,'Independent encoded FP64 witness'
 return actual,expected
