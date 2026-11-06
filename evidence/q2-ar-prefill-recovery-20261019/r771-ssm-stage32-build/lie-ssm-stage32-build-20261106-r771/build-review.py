# SPDX-License-Identifier: MIT
"""Independently recheck compiled SSM objects, unchanged archives and CTests."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import sys
import traceback
import xml.etree.ElementTree as ET

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())


def check(root):
    w = root / 'workspace'
    p = read(root / 'plan.json')
    assert p['GPU_masked'] and not p['model_inference']
    case = read(root / 'build-case-result.json')
    assert case['actual_exit_code'] == 0 and not case['timed_out']
    inventory = read(root / 'workspace-inputs.json')
    for name, row in inventory.items():
        assert (w / name).stat().st_size == row['bytes'] and sha(w / name) == row['sha256'], name
    contract = read(w / 'input-contract.json')
    receipt = read(w / 'build-receipt.json')
    assert receipt['passed'] and receipt['contract'] == contract
    assert receipt['actual_CTests'] == 8
    assert receipt['numerical_translation_units_compiled'] == 1
    assert receipt['native_numerical_sources_recompiled'] == 0
    assert not any(receipt[k] for k in ('GPU_used', 'model_inference', 'performance_measured',
                                      'numerical_GPU_qualified', 'normal_default_changed', 'future_grant'))
    commands = read(w / 'commands.json')
    assert commands == receipt['commands'] and len(commands) == 6
    assert [r['name'] for r in commands] == ['numerical-configure', 'numerical-build',
        'numerical-CTest', 'qualifier-configure', 'qualifier-build', 'qualifier-CTest']
    assert all(r['actual_exit_code'] == 0 for r in commands)
    for stem, names in {
        'numerical-CTest': {'ssm-stage32-entry-normal', 'ssm-stage32-entry-sanitized',
            'ssm-stage32-composition', 'ssm-stage32-audit-controls', 'ssm-stage32-address-normal', 'ssm-stage32-address-sanitized'},
        'qualifier-CTest': {'ssm-stage32-qualification-composition', 'ssm-stage32-audit-controls'},
    }.items():
        cases = ET.parse(w / (stem + '.xml')).getroot().findall('testcase')
        assert len(cases) == len(names) and {r.attrib['name'] for r in cases} == names
        assert all(r.get('status', 'run') == 'run' and not any(
            r.find(t) is not None for t in ('failure', 'error', 'skipped')) for r in cases)
    numeric = read(w / 'numerical-build/compile_commands.json')
    hip = [r for r in numeric if Path(r['file']).suffix == '.hip']
    assert len(hip) == 1 and Path(hip[0]['file']).name == 'ssm-stage32-probe.hip'
    flags = shlex.split(hip[0]['command']) if 'command' in hip[0] else hip[0]['arguments']
    assert '-mcumode' not in flags and {'-ffast-math', '-fno-finite-math-only'}.issubset(flags)
    assert {Path(r['file']).name for r in numeric} == {'ssm-stage32-probe.hip',
        'test-entry.cpp', 'qwen_f16_projection.c', 'qwen_ssm_component.c', 'test-ssm-stage32-address.c'}
    client = read(w / 'client-build/compile_commands.json')
    assert len(client) == 2 and {Path(r['file']).name for r in client} == {
        'ssm-stage32-gpu.cpp', 'capture-loaded-main.cpp'}
    for key in ('native_archive', 'matrix_archive'):
        row = contract[key]
        assert sha(w / row['path']) == row['sha256']
    sys.path.insert(0, str(w / 'tools/qualification'))
    spec = importlib.util.spec_from_file_location('independent_ssm_audit',
        w / 'tools/qualification/ssm-stage32-audit.py')
    auditor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auditor)
    actual = auditor.audit(w / 'native.o', w / 'candidate.o', contract,
        root / 'independent-numerical-images', '/opt/rocm/llvm/bin/llvm-readelf',
        '/opt/rocm/llvm/bin/llvm-objdump')
    assert actual == receipt['static_audit']
    from hip_codeobjects import verify_expected_codeobjects
    roles = {role: dict(path=str(w / ('expected-' + role + '.hsaco')),
        symbol=actual['objects'][arm]['projection']['full_metadata']['.name'],
        function_sha256=actual['objects'][arm]['projection']['ISA']['code_sha256'])
        for role, arm in [('parent', 'native'), ('candidate', 'candidate')]}
    binary = w / receipt['binary']['path']
    assert sha(binary) == receipt['binary']['sha256']
    images = verify_expected_codeobjects(binary, root / 'independent-linked-images', roles)
    for role in roles:
        for key in ('expected_image_sha256', 'expected_image_bytes', 'reached_symbol',
                    'function_sha256', 'function_bytes'):
            assert images[role][key] == receipt['exact_linked_images'][role][key]
    assert json.loads((w / 'masked-build-info.stdout').read_bytes()) == receipt['binary']['build_info']
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), GPU_used=False,
        model_inference=False, actual_CTests=8, original_inputs_verified=len(inventory),
        numerical_translation_units_compiled=1, native_numerical_sources_recompiled=0,
        actual_complete_images_reverified=True, actual_GPU_numerics=False,
        performance_assessed=False, binary=receipt['binary'],
        function_symbols=actual['function_symbols'], future_grant=False)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    result = dict(passed=False, GPU_used=False, plan_sha256=sha(root / 'plan.json'))
    try:
        result.update(check(root))
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    (root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=result['passed'], error=result.get('error'))))
    raise SystemExit(0 if result['passed'] else 1)
