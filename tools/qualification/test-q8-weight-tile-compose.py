# SPDX-License-Identifier: MIT
import importlib.util
import json
from pathlib import Path
R=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('composer',Path(__file__).with_name('q8-weight-tile-compose.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
raw=(R/'kernels/hip/qwen_flash/q8_k_cooperative_body.inc').read_bytes()
changed,proof=m.compose(raw)
assert proof['reverse_projection_exact'] and proof['input_loads_products_FMAs_reduction_barrier_geometry_unchanged']
negative=0
for old,new in m.EDITS:
    for bad in (raw.replace(old.encode(),b'',1),raw+old.encode(),raw+new.encode()):
        try:m.compose(bad)
        except ValueError:negative+=1
        else:raise AssertionError('Missing/ambiguous/repeated edit accepted')
try:m.compose(changed)
except ValueError:negative+=1
else:raise AssertionError('Repeated composition accepted')
assert negative==10
print(json.dumps(dict(passed=True,GPU_used=False,reversible_edits=3,negative_controls=negative,canonical_sha256=proof['canonical_sha256'])))
