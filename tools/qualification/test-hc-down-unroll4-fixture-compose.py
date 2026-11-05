# SPDX-License-Identifier: MIT
"""Exercise the exact source composition and all missing/duplicate anchors."""
import ast
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('unroll4_fixture', H / 'hc-down-unroll4-fixture-compose.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
inputs = dict(fixture='hc-down-chain-gpu.cpp', reader='review-hc-down-buffer.py',
              **{'reader-base': 'review-hc-down-chain.py', 'gpu': 'hc-down-buffer-gpu.cpp'})
refused = 0
for kind, name in inputs.items():
    raw = (H / name).read_bytes()
    body, proof = m.compose(kind, raw)
    assert proof['reverse_projection_exact'] and not proof['numerical_array_oracles_changed']
    for old, new in m.EDITS[kind]:
        for bad in (raw.replace(old.encode(), b'/* missing protocol anchor */'),
                    raw + b'\n' + old.encode()):
            try:
                m.compose(kind, bad)
            except ValueError:
                refused += 1
            else:
                raise AssertionError('Missing or duplicate protocol anchor accepted')
    for bad in (body, raw + b'\0'):
        try:
            m.compose(kind, bad)
        except ValueError:
            refused += 1
        else:
            raise AssertionError('Already composed source or embedded NUL accepted')
    if kind in ('reader-base', 'reader'):
        ast.parse(body)
raw=(H/'hc-down-chain-gpu.cpp').read_bytes().replace(b'G=16,K=10240',b'G=32,K=10240')
try:
    m.compose('fixture',raw)
except ValueError:
    refused += 1
else:
    raise AssertionError('Changed guard geometry accepted')
assert refused == 31
print(json.dumps(dict(passed=True, GPU_used=False, kinds=4,
    reversible_protocol_edits=11, refused_controls=refused,
    full_array_FP64_graph_and_timing_oracles_preserved=True)))
