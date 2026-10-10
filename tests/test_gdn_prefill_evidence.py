# SPDX-License-Identifier: MIT
"""Private evidence-parser counterexamples; synthetic bytes are not inference."""
from pathlib import Path
import importlib.util
import json
import struct

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prefill_evidence_test', ROOT / 'tools/tensorfold-v061/gdn-prefill-evidence.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
params = [1, 1, 8, 24, struct.unpack('<I', struct.pack('<f', 1e-6))[0], 48]
# Explicit ABI1 one-row geometry, independently checked against the C contract.
sizes = (16480, 30720, 40960, 1572864, 96, 96, 256, 6144, 384,
         1572864, 30720, 4096, 4096, 6144, 96, 96, 6144)
packet = bytearray(b'LIEGPF1\0' + struct.pack('<6I', *params))
mutable_offset, expected = None, bytearray()
for i, size in enumerate(sizes):
    packet.extend(struct.pack('<Q', size))
    if i == 7:
        mutable_offset = len(packet)
    packet.extend(bytes([0xa5 if i >= 7 else 0x37]) * size)
    if i >= 7:
        data = bytes([i]) * size
        packet.extend(data)
        expected.extend(data)
packet = bytes(packet)
if v.packet_outputs(packet, params) != expected:
    raise RuntimeError('Private evidence control rejected')


def edit(at, data):
    result = bytearray(packet)
    result[at:at + len(data)] = data
    return bytes(result)


mutations = (
    ('magic', edit(0, b'BAD')),
    ('abi', edit(8, struct.pack('<I', 2))),
    ('rows', edit(12, struct.pack('<I', 0))),
    ('heads', edit(20, struct.pack('<I', 48))),
    ('epsilon', edit(24, struct.pack('<I', 0))),
    ('sms', edit(28, struct.pack('<I', 0))),
    ('oversized-span', edit(32, struct.pack('<Q', 2**63))),
    ('wrong-span', edit(32, struct.pack('<Q', sizes[0] + 1))),
    ('mutable-sentinel', edit(mutable_offset, b'\0')),
    ('truncated-length', packet[:35]),
    ('truncated-output', packet[:-1]),
    ('trailing-bytes', packet + b'\0'),
)
controls = []
for name, data in mutations:
    # Bind changed headers to the fixture metadata too, to test semantic checks.
    metadata = list(struct.unpack_from('<6I', data, 8)) if len(data) >= 32 else params
    try:
        v.packet_outputs(data, metadata)
    except RuntimeError as error:
        controls.append({'name': name, 'refused': True, 'reason': str(error)})
    else:
        raise RuntimeError('Corrupt evidence accepted: ' + name)
print(json.dumps({'scope': 'Synthetic evidence-parser controls only; no model arithmetic',
                  'mutations_refused': len(controls), 'controls': controls, 'gpu_run': False, 'exit_code': 0}))
