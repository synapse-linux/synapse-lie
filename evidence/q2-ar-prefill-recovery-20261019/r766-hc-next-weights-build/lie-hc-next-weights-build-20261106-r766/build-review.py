# SPDX-License-Identifier: MIT
"""Independently rehash inputs, all actual test records and complete function bytes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())


def check(r):
    w = r / 'workspace'
    case, p = read(r / 'build-case-result.json'), read(r / 'plan.json')
    assert case['actual_exit_code'] == 0 and not case['timed_out'] and p['GPU_masked']
    inventory = read(r / 'workspace-inputs.json')
    for name, row in inventory.items():
        assert (w / name).stat().st_size == row['bytes'] and sha(w / name) == row['sha256'], name
    b = read(w / 'build-receipt.json')
    assert b['passed'] and b['actual_CTests'] == 10 and b['skipped_CTests'] == 0
    assert not any(b[k] for k in ('GPU_used', 'model_inference', 'actual_GPU_numerics',
        'operator_performance_assessed', 'normal_default_changed', 'future_grant', 'native_normal_archive_modified'))
    commands = read(w / 'commands.json')
    assert commands == b['commands'] and [x['name'] for x in commands] == ['configure', 'build', 'CTest']
    assert all(x['actual_exit_code'] == 0 for x in commands)
    tests = ET.parse(w / 'CTest.xml').getroot().findall('testcase')
    names = {'hc-next-weights-' + kind + '-' + mode for kind in ('address', 'binding', 'entry', 'graph')
        for mode in ('normal', 'sanitized')} | {'hc-next-weights-source-composition', 'hc-next-weights-audit-controls'}
    assert len(tests) == 10 and {x.attrib['name'] for x in tests} == names
    assert all(x.get('status', 'run') == 'run' and not any(x.find(k) is not None for k in
        ('failure', 'error', 'skipped')) for x in tests)
    c = read(w / 'input-contract.json')
    assert b['contract'] == c and sha(w / 'candidate.o') == b['object']['sha256']
    for name, digest in c['input_sha256'].items(): assert sha(w / name) == digest, name
    sys.path.insert(0, str(w / 'tools/qualification'))
    spec = importlib.util.spec_from_file_location('hc_weights_independent_audit', w / 'tools/qualification/hc-next-weights-audit.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    actual = m.audit(w / 'candidate.o', w / c['reference_image']['path'], c['reference_image']['sha256'],
        c['native_function_sha256'], r / 'independent-numerical-images',
        '/opt/rocm/llvm/bin/llvm-readelf', '/opt/rocm/llvm/bin/llvm-objdump')
    expected = b['static_audit']
    for key in ('pair', 'native_complete_function_metadata_descriptor_exact', 'reference_image_sha256',
                'object_sha256', 'function_symbols', 'candidate_raw_b128_present'):
        assert actual[key] == expected[key], key
    assert actual['image']['sha256'] == expected['image']['sha256']
    for role in ('parent', 'candidate'):
        for key in ('metadata', 'ISA', 'descriptor_hex', 'disassembly_body_sha256'):
            assert actual['resources'][role][key] == expected['resources'][role][key], (role, key)
    return dict(passed=True, plan_sha256=sha(r / 'plan.json'), GPU_used=False, model_inference=False,
        actual_CTests=10, skipped_CTests=0, original_inputs_verified=len(inventory),
        native_control_function_metadata_descriptor_exact=True, complete_private_code_reverified=True,
        object=b['object'], actual_GPU_numerics=False, operator_performance_assessed=False,
        normal_default_changed=False, future_grant=False)


if __name__ == '__main__':
    r = Path(sys.argv[1]); x = dict(passed=False, GPU_used=False, plan_sha256=sha(r / 'plan.json'))
    try: x.update(check(r))
    except BaseException as exc: x.update(error=repr(exc), traceback=traceback.format_exc())
    (r / 'independent-review.json').write_text(json.dumps(x, indent=2) + '\n')
    print(json.dumps(dict(passed=x['passed'], error=x.get('error'))))
    raise SystemExit(0 if x['passed'] else 1)
