# SPDX-License-Identifier: MIT
"""Independent masked diagnostic-build audit; no GPU numerical claim."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def check(root):
    p = json.loads((root / 'plan.json').read_bytes())
    assert p['GPU_masked'] and not p['model_inference'] and not p['model_payload_access']
    status = json.loads((root / 'build-case-result.json').read_bytes())
    assert status['actual_exit_code'] == 0 and status['timed_out'] is False
    w = root / 'workspace'
    inventory = json.loads((root / 'workspace-inputs.json').read_bytes())
    for name, pin in inventory.items():
        assert (w / name).stat().st_size == pin['bytes'] and sha(w / name) == pin['sha256'], name
    contract = json.loads((w / 'contract.json').read_bytes())
    receipt = json.loads((w / 'build-receipt.json').read_bytes())
    assert receipt['passed'] and receipt['host_translation_units_compiled'] == 1
    assert receipt['numerical_translation_units_compiled'] == 0 and receipt['numerical_objects_unchanged']
    assert not receipt['GPU_used'] and not receipt['actual_GPU_numerics'] and not receipt['actual_operator_timing']
    commands = json.loads((w / 'commands.json').read_bytes())
    assert len(commands) == 3 and all(row['actual_exit_code'] == 0 for row in commands)
    assert commands[0]['argv'][0] == '/usr/bin/c++' and commands[0]['argv'].count('-c') == 1
    assert commands[0]['argv'][-4:] == ['-c', str(w / 'fixture.cpp'), '-o', str(w / 'fixture.o')]
    assert commands[1]['argv'][0] == '/usr/bin/c++' and '-c' not in commands[1]['argv']
    assert commands[2]['argv'] == [str(w / 'fixture'), '--build-info']
    assert json.loads((w / 'command-2.stdout').read_bytes()) == contract['expected_build_info']
    assert sha(w / 'fixture') == receipt['binary']['sha256']
    sys.path.insert(0, str(w))
    from hip_codeobjects import extract_codeobjects
    images = extract_codeobjects(w / 'fixture', root / 'independent-numerical-images')
    assert len(images) == 2 and Counter(sha(path) for path in images) == Counter(contract['expected_image_sha256'].values())
    for role in ('parent', 'candidate'):
        symbol_bytes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--symbols', '--wide', str(w / ('expected-' + role + '.hsaco'))])
        prefix = 'NATIVE' if role == 'parent' else 'PRIVATE'
        for suffix in ('NORMAL', 'WITNESS'):
            assert contract['graph_definitions']['LIE_HCU_' + prefix + '_' + suffix].encode() in symbol_bytes
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), GPU_used=False,
                model_inference=False, inputs_verified=len(inventory),
                host_translation_units_compiled=1, numerical_translation_units_compiled=0,
                both_whole_numerical_images_exact=True, all_four_numerical_functions_present=True,
                source_failure_retention_only=True, actual_GPU_numerics=False,
                performance_assessed=False, future_grant=False)


root = Path(sys.argv[1])
result = dict(passed=False, plan_sha256=sha(root / 'plan.json'), GPU_used=False, model_inference=False)
try:
    result.update(check(root))
except BaseException as error:
    result.update(error=repr(error), traceback=traceback.format_exc())
(root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=result['passed'], error=result.get('error'))), flush=True)
raise SystemExit(0 if result['passed'] else 1)
