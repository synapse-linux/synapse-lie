# SPDX-License-Identifier: MIT
"""Refuse missing/ambiguous edits; keep arithmetic and barriers verbatim."""
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hc_packed', H/'hc-down-packed-compose.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
raw = (H.parents[1]/'kernels/hip/qwen_flash/hc_down_f16_body.inc').read_bytes()
body, record = m.compose(raw)
assert record['reverse_projection_exact'] and record['reversible_edits'] == 5
assert body != raw and not record['arithmetic_or_K_order_changed']
assert not record['barriers_or_global_loads_changed']
rejected = 0
for old, _ in m.EDITS:
    for mutant in (raw.replace(old.encode(), b'/* missing anchor */'),
                   raw + b'\n' + old.encode()):
        try:
            m.compose(mutant)
        except AssertionError:
            rejected += 1
        else:
            raise AssertionError('Ambiguous source accepted')
for mutant in (body, raw + b'\0'):
    try:
        m.compose(mutant)
    except AssertionError:
        rejected += 1
    else:
        raise AssertionError('Invalid source accepted')
assert rejected == 12
print(json.dumps(dict(GPU_used=False, reverse_projection_exact=True,
                     altered_source_refusals=rejected)))
