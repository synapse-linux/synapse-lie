# SPDX-License-Identifier: MIT
"""CPU-only source invariants and rejecting anchors; no numerical forward."""
import importlib.util
import json
from pathlib import Path

Q=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ssm_cu',Q/'ssm-cu-mode-compose.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
raw=m.inputs()
files,proof=m.compose(*raw)
assert proof['passed'] and not proof['HIP_compiled'] and not proof['GPU_tested']
assert proof['body_proof']['reverse_projection_exact']
assert proof['complete_two_launch_entry_preserved']
assert files['ssm-cu-mode-preamble.inc'].count(b'__global__')==1
assert files['ssm-cu-mode-kernel.inc'].count(b'__global__')==1
assert b'extern "C"'not in files['ssm-cu-mode-preamble.inc']
refused=[]
for index,old,new in [
    (0,m.MARKER,'changed helper boundary'),
    (0,'struct AttentionProjectionOutput {','struct ChangedOutput {'),
    (0,m.BOUNDARY+'(','ChangedBoundary('),
    (1,m.grid.BEFORE,'changed block owner'),
    (2,'#include "lie/qwen_ssm_grid.h"','#include "changed.h"'),
    (2,m.KERNEL+'(','ChangedKernel('),
    (3,m.ENTRY+'(','changed_entry('),
    (3,'hipGetLastError()','changed_error()'),
    (3,'if(!lie_qwen_ssm_lds_layout_plan(','if(!changed_plan('),
    (4,'#include "ssm-grid4-fixed-entry.inc"','#include "changed.inc"')]:
    changed=list(raw)
    assert old.encode()in changed[index]
    changed[index]=changed[index].replace(old.encode(),new.encode(),1)
    try:m.compose(*changed)
    except (AssertionError,ValueError):refused.append([index,old])
    else:raise AssertionError('Accepted changed source anchor: '+old)
assert len(refused)==10
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,
    full_numerical_source_reverse_projection_exact=True,
    complete_native_entry_preserved=True,negative_source_controls=len(refused))))
