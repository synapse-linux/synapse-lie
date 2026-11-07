# SPDX-License-Identifier: MIT
"""Review the isolated HTTP relink without model inference or harness changes."""
import hashlib
import json
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())
root = Path(sys.argv[1])
r = dict(passed=False, plan_sha256=sha(root / 'plan.json'), future_grant=False)
try:
    w = root / 'workspace'
    c = read(w / 'contract.json')
    b = read(w / 'build/build-receipt.json')
    assert read(root / 'build-case-result.json')['actual_exit_code'] == 0
    assert b['passed'] and b['actual_CTests'] == 2 and not b['GPU_used'] and not b['numerical_compilation']
    for name, pin in read(root / 'workspace-inputs.json').items():
        assert sha(w / name) == pin['sha256'], name
    for pin in c['retained_link_inputs']:
        assert sha(pin['path']) == pin['sha256']
    assert sha(w / 'build/fatbin.bin') == read(w / 'parent-build-receipt.json')['shared_fatbin_sha256']
    tests = ET.parse(w / 'build/tests.xml').getroot().findall('.//testcase')
    assert {x.get('name') for x in tests} == {'http-errors-normal', 'http-errors-sanitized'}
    assert all(x.find(t) is None for x in tests for t in ('failure', 'error', 'skipped'))
    assert all(x['actual_exit_code'] == 0 for x in b['commands'])
    for row in b['binaries'].values():
        assert sha(w / row['path']) == row['sha256']
    r.update(passed=True, actual_CTests=2, ASan_UBSan_LSan_passed=True,
             original_numerical_fatbin_unchanged=True, original_model_archives_unchanged=True,
             model_inference=False, GPU_used=False, binaries=b['binaries'])
    code = 0
except BaseException as exc:
    r.update(error=repr(exc), traceback=traceback.format_exc())
    code = 1
(root / 'independent-review.json').write_text(json.dumps(r, indent=2) + '\n')
print(json.dumps(r))
raise SystemExit(code)
