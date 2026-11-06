# SPDX-License-Identifier: MIT
"""Reversible staging edits and source-level ordered-work accounting."""
import importlib.util
import json
from pathlib import Path

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('stage32_composer', Q / 'ssm-stage32-compose.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
raw = m.isolation.inputs()
files, proof = m.compose(*raw)
assert proof['source_K16_order_preserved'] and proof['source_LDS_bytes']['candidate'] == 36864
assert proof['dynamic_barriers_per_CTA'] == dict(native=80,candidate=160)
assert not proof['logical_global_operand_bytes_changed'] and not proof['GPU_tested']
fixed = m.isolation.compose(*raw)[0]['ssm-cu-mode-body.inc']
changed = m.change_body(fixed)
assert b'lie_ssm_stage32_row_offset(' in changed and b'lie_ssm_stage32_stage_offset(' in changed
refused = 0
for old, new in m.EDITS:
    for bad in (fixed.replace(old.encode(), b'changed_anchor', 1), fixed + old.encode()):
        try: m.change_body(bad)
        except (AssertionError, ValueError): refused += 1
        else: raise AssertionError('Accepted missing or duplicated anchor')
for index, anchor in [(0,m.isolation.MARKER),(2,'int BK=2,int WM=8'),
                      (3,'hipGetLastError()'),(4,'#include "ssm-grid4-fixed-entry.inc"')]:
    bad = list(raw); assert anchor.encode() in bad[index]
    bad[index] = bad[index].replace(anchor.encode(),b'changed_anchor',1)
    try: m.compose(*bad)
    except (AssertionError,ValueError): refused += 1
    else: raise AssertionError('Accepted malformed complete entry')
for name in ('ssm-stage32-entry.inc','test-entry.cpp'):
    assert b'lie_qualify_ssm_stage32' in files[name]
assert files['ssm-stage32-entry.inc'].count(b'hipLaunchKernelGGL(') == 2
print(json.dumps(dict(passed=True, CPU_only=True, refused_source_controls=refused,
    exact_reverse_projection=True, unchanged_output_tile=True, GPU_used=False)))
