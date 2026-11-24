# SPDX-License-Identifier: MIT
import importlib.util
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('hc_buffer_fixture_compose',HERE/'hc-down-packed-fixture-compose.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
refusals=0
for kind,name in (('fixture','hc-down-chain-gpu.cpp'),('reader','review-hc-down-chain.py')):
    raw=(HERE/name).read_bytes();body,proof=module.compose(kind,raw)
    assert proof['reverse_projection_exact'] and not proof['numerical_array_oracles_changed']
    old,new=module.EDITS[kind]
    for bad in (raw.replace(old.encode(),b'/* missing protocol anchor */'),
                raw+b'\n'+old.encode(),body,raw+b'\0'):
        try:module.compose(kind,bad)
        except AssertionError:refusals+=1
        else:raise AssertionError('Ambiguous, changed or already-composed input accepted')
assert refusals==8
print(json.dumps(dict(passed=True,GPU_used=False,reversible_protocol_edits=2,
    numerical_oracle_functions_AST_unchanged=len(module.ORACLES),refusals=refusals)))
