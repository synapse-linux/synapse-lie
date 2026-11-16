# SPDX-License-Identifier: MIT
"""Synthetic IEEE-754 representation checks; no model or GPU arithmetic."""
import struct
import subprocess
import sys

cases = list(range(0))
for h in range(65536):
    if h & 0x7c00 != 0x7c00:
        x = struct.unpack('<e', struct.pack('<H', h))[0]
        cases.append(struct.unpack('<I', struct.pack('<f', x))[0])
for h in range(0x7bff):
    a = struct.unpack('<e', struct.pack('<H', h))[0]
    b = struct.unpack('<e', struct.pack('<H', h + 1))[0]
    bits = struct.unpack('<I', struct.pack('<f', (a + b) / 2))[0]
    for v in (bits - 1, bits, bits + 1):
        cases.extend((v, v | 0x80000000))
cases += [0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000,
          0x7fc00000, 0x7f800001, 0xffc00001, 0x7f7fffff, 0xff7fffff]
for x in (65519., 65520., 65521., -65519., -65520., -65521.):
    cases.append(struct.unpack('<I', struct.pack('<f', x))[0])
data = b''.join(struct.pack('<I', b) for b in cases)
p = subprocess.run([sys.argv[1]], input=data, capture_output=True, timeout=30)
assert p.returncode == 0, p.stderr.decode(errors='replace')
assert len(p.stdout) == len(cases) * 3
for i, bits in enumerate(cases):
    x = struct.unpack('<f', struct.pack('<I', bits))[0]
    try:
        value = struct.pack('<e', x)
        ok = bits & 0x7f800000 != 0x7f800000
    except OverflowError:
        ok = False
    want = bytes([1]) + value if ok else bytes([0, 0x5a, 0xa5])
    assert p.stdout[3*i:3*i+3] == want, f'format case {i} failed'
print(f'HOST synthetic representation cases: {len(cases)}; PASS; NOT INFERENCE')
