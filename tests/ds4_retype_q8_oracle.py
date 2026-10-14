#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate finite F16/Q8 byte fixtures with the pinned upstream function."""
import ast
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
source = Path(__file__).resolve().parents[1] / 'third_party/ds4-spark-top5/reference/qwen4_graft_shared.py'
manifest = json.loads((source.parent / 'SOURCES.json').read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest['files'][source.name]['sha256']
tree = ast.parse(source.read_text())
function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'quantize_q8_0')
scope = {'np': np}
exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), scope)
# Every finite F16 pattern, regrouped randomly to exercise heterogeneous scales.
bits = np.arange(65536, dtype='<u2')
bits[(bits & 0x7c00) == 0x7c00] = 0
rng = np.random.default_rng(314814)
shuffled = bits.copy(); rng.shuffle(shuffled)
# Exact halfway values, signed zero, and subnormal-scale blocks.
ties = np.array([127, -127, .5, -.5, 1.5, -1.5, 2.5, -2.5] * 4, dtype='<f2')
zeros = np.zeros(32, dtype='<f2'); zeros[::2] = -0.0
subnormal = np.arange(32, dtype='<u2').view('<f2')
weights = np.concatenate([bits.view('<f2'), shuffled.view('<f2'), ties, zeros, subnormal]).reshape(-1,32)
expected = scope['quantize_q8_0'](weights)
output = Path(sys.argv[1])
payload = struct.pack('<Q', weights.size) + weights.astype('<f2').tobytes() + expected
output.write_bytes(payload)
print(json.dumps({'source_sha256': manifest['files'][source.name]['sha256'],
    'fixture_sha256': hashlib.sha256(payload).hexdigest(), 'elements': int(weights.size),
    'blocks': int(weights.shape[0]), 'numpy': np.__version__, 'oracle': 'unmodified upstream function AST'}))
