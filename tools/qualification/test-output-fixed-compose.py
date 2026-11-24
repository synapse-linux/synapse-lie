# SPDX-License-Identifier: MIT
"""Refuse changed source anchors and prove reversible guard-only composition."""
import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('output_fixed_compose',H/'output-fixed-compose.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
raw=(H.parents[1]/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()
changed,p=m.compose(raw);assert changed!=raw and p['reverse_projection_exact']
refused=0
for old,_ in m.EDITS:
    for mutant in (raw.replace(old.encode(),b'/* missing anchor */'),raw+b'\n'+old.encode()):
        try:m.compose(mutant)
        except AssertionError:refused+=1
        else:raise AssertionError('Altered or ambiguous source accepted')
for mutant in (changed,raw+b'\0'):
    try:m.compose(mutant)
    except AssertionError:refused+=1
    else:raise AssertionError('Invalid source accepted')
assert refused==14
print(json.dumps(dict(passed=True,GPU_used=False,reverse_projection_exact=True,source_anchor_refusals=refused,original_arithmetic_and_barriers=True)))
