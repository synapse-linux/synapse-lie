# SPDX-License-Identifier: MIT
"""Every unpermitted descriptor control bit must refuse a geometry candidate."""
import importlib.util
import json
from pathlib import Path
import struct

path=Path(__file__).with_name('q2-feature64-images.py')
spec=importlib.util.spec_from_file_location('Q2_descriptor_contract',path)
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
native=bytes((i*71+3)%256 for i in range(64))
candidate=bytearray(native)
candidate[:4]=struct.pack('<I',12416)
candidate[16:24]=struct.pack('<q',4096)
value=struct.unpack_from('<I',candidate,48)[0]
struct.pack_into('<I',candidate,48,(value&~63)|15)
audit.candidate_descriptor_controls(native,bytes(candidate))
allowed=set(range(32))|set(range(16*8,24*8))|set(range(48*8,48*8+6))
refused=0
for bit in range(512):
    if bit in allowed:continue
    changed=bytearray(candidate);changed[bit//8]^=1<<(bit%8)
    try:audit.candidate_descriptor_controls(native,bytes(changed))
    except ValueError:refused+=1
    else:raise AssertionError('Unpermitted descriptor bit accepted: '+str(bit))
for a,b in [(b'',native),(native,b''),(native+bytes(1),native)]:
    try:audit.candidate_descriptor_controls(a,b)
    except ValueError:refused+=1
    else:raise AssertionError('Wrong descriptor extent accepted')
assert refused==413
print(json.dumps(dict(passed=True,control_bit_refusals=410,extent_refusals=3,GPU_used=False)))
