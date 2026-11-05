# SPDX-License-Identifier: MIT
"""Rehash inputs; rerun complete ELF and linked-image gates independently."""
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
    c, r = read(w / 'input-contract.json'), read(w / 'build-receipt.json')
    assert r['passed'] and r['contract'] == c and r['actual_CTests'] == 10
    assert r['numerical_translation_units_compiled'] == 1
    assert r['native_control_copy_recompiled'] and r['native_control_full_function_exact']
    assert not any(r[k] for k in ('GPU_used', 'model_inference', 'performance_measured',
        'numerical_GPU_qualified', 'original_native_archive_changed', 'normal_default_changed', 'future_grant'))
    commands = read(w / 'commands.json')
    assert commands == r['commands'] and len(commands) == 6
    assert [x['name'] for x in commands] == ['numerical-configure', 'numerical-build',
        'numerical-CTest', 'qualifier-configure', 'qualifier-build', 'qualifier-CTest']
    assert all(x['actual_exit_code'] == 0 for x in commands)
    suites = {'numerical-CTest': {'hc-down-unroll4-entry-normal', 'hc-down-unroll4-entry-sanitized',
        'hc-down-unroll4-composition', 'hc-down-unroll4-audit-controls'},
        'qualifier-CTest': {'hc-down-unroll4-graph-normal', 'hc-down-unroll4-graph-sanitized',
        'hc-down-unroll4-origin-normal', 'hc-down-unroll4-origin-sanitized',
        'hc-down-unroll4-fixture-composition', 'hc-down-unroll4-real-reader'}}
    for stem, names in suites.items():
        rows = ET.parse(w / (stem + '.xml')).getroot().findall('testcase')
        assert len(rows) == len(names) and {x.attrib['name'] for x in rows} == names
        assert all(x.get('status', 'run') == 'run' and not any(
            x.find(t) is not None for t in ('failure', 'error', 'skipped')) for x in rows)
    compiled = read(w / 'numerical-build/compile_commands.json')
    hip = [x for x in compiled if Path(x['file']).suffix == '.hip']
    assert len(hip) == 1 and Path(hip[0]['file']).name == 'hc-down-unroll4-probe.hip'
    flags = shlex.split(hip[0]['command']) if 'command' in hip[0] else hip[0]['arguments']
    assert {'-O3', '-ffast-math', '-fno-finite-math-only'}.issubset(flags) and '-mcumode' not in flags
    for name, digest in c['input_sha256'].items():
        assert sha(w / name) == digest
    assert sha(w / c['native_archive']['path']) == c['native_archive']['sha256']
    assert sha(w / 'fallback.o') == c['fallback_object_sha256']
    sys.path.insert(0, str(w / 'tools/qualification'))
    spec = importlib.util.spec_from_file_location('hc_independent_unroll4_audit',
        w / 'tools/qualification/hc-down-unroll4-audit.py')
    a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    actual = a.audit(w / 'candidate.o', w / c['reference_image']['path'],
        c['reference_image']['sha256'], c['native_function_sha256'], root / 'independent-numerical-images',
        '/opt/rocm/llvm/bin/llvm-readelf', '/opt/rocm/llvm/bin/llvm-objdump')
    expected = r['static_audit']
    for key in ('passed', 'native_full_function_metadata_descriptor_exact', 'pair',
                'reference_image_sha256', 'function_symbols', 'resources'):
        assert actual[key] == expected[key], key
    assert actual['image']['sha256'] == expected['image']['sha256']
    from hip_codeobjects import verify_expected_codeobjects
    roles = {role: dict(path=str(w / 'expected-hc-pair.hsaco'), symbol=actual['function_symbols'][role],
        function_sha256=actual['resources'][role]['ISA']['code_sha256']) for role in ('parent', 'candidate')}
    binary = w / r['binary']['path']
    assert sha(binary) == r['binary']['sha256']
    images = verify_expected_codeobjects(binary, root / 'independent-linked-images', roles)
    for role in roles:
        for key in ('expected_image_sha256', 'expected_image_bytes', 'reached_symbol',
                    'function_sha256', 'function_bytes'):
            assert images[role][key] == r['exact_linked_images'][role][key]
    assert read(w / 'masked-build-info.stdout') == r['binary']['build_info']
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), GPU_used=False,
        model_inference=False, actual_CTests=10, original_inputs_verified=len(inventory),
        numerical_translation_units_compiled=1, native_control_copy_recompiled=True,
        native_control_full_function_exact=True, original_native_archive_changed=False,
        actual_complete_images_reverified=True, actual_GPU_numerics=False,
        performance_assessed=False, binary=r['binary'], function_symbols=actual['function_symbols'],
        future_grant=False)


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
