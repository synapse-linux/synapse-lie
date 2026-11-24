# SPDX-License-Identifier: MIT
"""Asymmetric archive/oracle corruption tests; CPU fixture only."""
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

source = Path(__file__).with_name('review-attention-mask-observer.py')
spec = importlib.util.spec_from_file_location('lie_model_masks_review', source)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)
shape = dict(rows=7, mask_words=2050, layers=2, depths=[8192, 262144])
records, groups, mask_size = 4, 2, 7*2050*4
record_size = 148 + 2*mask_size + (groups*7+2)*4
base = bytearray(b'LIEAMO1\0'+struct.pack('<10I', 1, 7, 2050, 2, 2, 8192, 262144, 0, 0, 4))
for index in range(records):
    depth_index, ordinal = divmod(index, 2)
    start = shape['depths'][depth_index]-7
    mask = bytearray()
    for row in range(7):
        for word in range(2050):
            # Distinct lanes, words, ordinal and depth; poisoned visibility tail.
            value = ((0x10204081 << (row % 3)) ^ (word*17+ordinal*11+depth_index)) & 0xffffffff
            mask += struct.pack('<I', value)
    values = review.module.oracle(mask, dict(rows=7, mask_words=2050, start_pos=start))
    base += b'ROW1'+struct.pack('<16I', index, depth_index, ordinal, 7, start, 2050,
                              24, 2, 256, 4, 2048, int(start >= 65536), 0, groups, 1, 1)
    base += struct.pack('<10Q', 0x1000, 0x2000, 0x3000, 0x4000, 0x100000,
                        0x5000, 0, 0x8000+depth_index*0x1000, 0xa000, 0x200004)
    base += mask+mask+struct.pack('<16I', review.GUARD, *values, review.GUARD)
base += b'END1'+struct.pack('<3I', records, 0, 1)
metadata = dict(complete=True, records=4, expected_records=4, actual_client_exit=0,
                first_error=0, diagnostic_only=True, model_timing_usable=False)
checks = 0
with tempfile.TemporaryDirectory(prefix='lie-model-mask-review-') as directory:
    root = Path(directory)
    path, meta = root/'masks.bin', root/'masks.meta.json'
    def check(body=base, description=metadata, expected=shape):
        path.write_bytes(body)
        meta.write_text(json.dumps(description))
        return review.check_archive(path, meta, expected)
    result = check()
    assert result['complete_counts_checked'] == 56 and len(result['records']) == 4
    assert result['model_provenance_proven'] is False and result['model_timing_usable'] is False
    def reject(body=base, description=metadata, expected=shape):
        global checks
        try:
            check(body, description, expected)
        except (AssertionError, ValueError):
            checks += 1
        else:
            raise AssertionError('Corrupt evidence was accepted')
    for index in [0, 7, *range(8, 48, 4), 48, *range(52, 116, 4),
                  *range(116, 196, 8), 196, 196+mask_size, 196+2*mask_size,
                  200+2*mask_size, 196+2*mask_size+60, len(base)-16, len(base)-4]:
        bad = bytearray(base)
        bad[index] ^= 1
        reject(bad)
    # Same corruption in before/after must still fail the independent counts.
    bad = bytearray(base)
    bad[196] ^= 1
    bad[196+mask_size] ^= 1
    reject(bad)
    for size in [0, 8, 48, len(base)-1]:
        reject(base[:size])
    reject(base+b'extra')
    for key in metadata:
        value = dict(metadata)
        value[key] = not value[key] if type(value[key]) is bool else value[key]+1
        reject(description=value)
    reject(description=dict(metadata, unexpected=True))
    reject(description=dict(metadata, actual_client_exit=False))
    reject(expected=dict(shape, depths=[262144, 8192]))
    reject(expected=dict(shape, rows=True))
    # A duplicate/reordered call ordinal and a different stream are rejected.
    for offset in [48+record_size+12, 48+record_size+116+6*8]:
        bad = bytearray(base)
        bad[offset] ^= 1
        reject(bad)
print(json.dumps(dict(passed=True, CPU_only=True, GPU_used=False, model_inference=False,
                      complete_fixture_counts=56, corruption_rejections=checks)))
if len(sys.argv) == 2:
    with tempfile.TemporaryDirectory(prefix='lie-model-mask-native-wire-') as directory:
        subprocess.run([sys.argv[1], '--archive', directory], check=True)
        native = Path(directory)/'1'
        checked = review.check_archive(native/'masks.bin', native/'masks.meta.json', shape)
        assert checked['complete_counts_checked'] == 56
        print(json.dumps(dict(C17_native_wire_checked=True, complete_counts_checked=56,
                              GPU_used=False, model_inference=False)))
