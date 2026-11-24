# SPDX-License-Identifier: MIT
"""Reject stale/ambiguous coefficient anchors without changing numerical oracles."""
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hc_weights_composer', H / 'hc-next-weights-compose.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
raw = (H.parents[1] / 'kernels/hip/qwen_flash/hc_moe_half_body.inc').read_bytes()
body, proof = m.compose(raw)
assert proof['reverse_projection_exact'] and proof['original_runtime_hidden_retained']
refused = 0
for old, _ in m.EDITS:
    for bad in (raw.replace(old.encode(), b'/* missing coefficient anchor */'), raw + b'\n' + old.encode()):
        try: m.compose(bad)
        except ValueError: refused += 1
        else: raise AssertionError('Ambiguous/missing original anchor accepted')
for bad in (body, raw + b'\0'):
    try: m.compose(bad)
    except ValueError: refused += 1
    else: raise AssertionError('Already edited or NUL source accepted')
assert refused == 6
print(json.dumps(dict(passed=True, actual_GPU_test=False, rejected_corruptions=refused,
    exact_reverse_projection=True, numerical_operations_and_barriers_preserved=True)))
