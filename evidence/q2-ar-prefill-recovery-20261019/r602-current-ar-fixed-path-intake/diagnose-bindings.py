# SPDX-License-Identifier: MIT
"""Inspect the retained failed reader without treating failure as a passing audit."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
ns = dict(__name__='__diagnose__', __file__=str(H/'analyze.py'))
try:
    exec(compile((H/'analyze.py').read_text(), str(H/'analyze.py'), 'exec'), ns)
except AssertionError:
    symbols = ns['symbols']
    bindings = ns['bindings']
    mismatch = {name: list(bindings[name].values()) for name in symbols if len(bindings[name]) != 1}
    near = {name: [k for k in bindings if name.split('<')[0] in k or k.split('<')[0] in name][:6] for name in mismatch}
    result = dict(reader_passed=False, symbols=len(symbols), mismatches=mismatch, near=near)
    (H/'binding-diagnosis.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(reader_passed=False,symbols=len(symbols), mismatches={k:len(v) for k,v in mismatch.items()},near=near)))
else:
    raise AssertionError('Expected retained reader failure no longer reproduced')
