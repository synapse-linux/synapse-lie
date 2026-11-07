# SPDX-License-Identifier: MIT
"""Independent actual Q8 compile/test, complete-machine and linked-image replay."""
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def check(root):
    w = root/'workspace'
    spec = importlib.util.spec_from_file_location('actual_q8_hint_build', w/'build-q8-weight-hint.py')
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    build.inputs(w)
    case = build.read(root/'build-case-result.json')
    assert case['actual_exit_code'] == 0 and not case['timed_out'] and case['GPU_masked']
    output = w/'build'
    r = build.read(output/'build-receipt.json')
    fixed = dict(passed=True, GPU_masked=True, GPU_used=False, model_inference=False,
        actual_numerical_HIP_units=0, reused_numerical_HIP_units=2, actual_fixture_HIP_units=2, actual_CTests=15,
        numerical_CTests=6, component_CTests=9, weight_only_IR_domain_verified=False,
        numerical_GPU_qualified=False, performance_measured=False,
        normal_default_changed=False, future_grant=False)
    for key, value in fixed.items():
        assert type(r[key]) is type(value) and r[key] == value, key
    assert build.tests(output/'numerical-tests.xml', build.NUMERICAL_TESTS) == 6
    assert build.tests(output/'component-tests.xml', build.COMPONENT_TESTS) == 9
    assert build.compiled(w/'inputs/original-numerical-compile-commands.json', 'numerical') == r['numerical_commands']
    assert build.compiled(output/'component/compile_commands.json', 'component') == r['component_commands']
    journal = build.read(output/'commands.json')
    assert journal == r['journal'] and all(row['actual_exit_code'] == 0 and not row['timed_out'] for row in journal)
    fixed_steps = [row['name'] for row in journal if not row['name'].startswith('IR-')]
    assert fixed_steps == ['numerical-configure', 'numerical-audit', 'numerical-CTest',
        'component-configure', 'component-compile', 'component-CTest', 'build-info']
    for row in build.read(output/'IR-records.json'):
        assert build.sha(w/row['bitcode']) == row['bitcode_sha256']
        assert build.sha(w/row['IR']) == row['IR_sha256']
    sys.path.insert(0, str(w/'tools/qualification'))
    audit = build.module('independent_q8_hint_audit', w/'tools/qualification/q8-weight-cache-hint-audit.py')
    old = r['numerical_audit']
    replay = audit.audit(w/'inputs/selected-cu.hsaco', old['objects']['control']['path'],
        old['objects']['candidate']['path'], root/'independent-machine-audit',
        '/opt/rocm/llvm/bin/llvm-readelf', '/opt/rocm/llvm/bin/llvm-objdump')
    assert replay['passed'] and replay['roles'] == old['roles']
    binary = w/r['binary']['path']
    assert build.sha(binary) == r['binary']['sha256'] and binary.stat().st_size == r['binary']['bytes']
    images = build.exact_linked_images(w, binary, replay, root/'independent-machine-audit', root/'independent-linked-images')
    for role in ['parent', 'candidate']:
        for key in ['expected_image_sha256', 'expected_image_bytes', 'reached_symbol', 'function_sha256', 'function_bytes']:
            assert images[role][key] == r['exact_linked_images'][role][key]
    assert build.read(output/'build-info.stdout') == r['binary']['build_info']
    return dict(**fixed, complete_machine_replay_identical=True,
        actual_linked_images_reverified=True, actual_compiler_IR_modules=r['actual_compiler_IR_modules'],
        binary=r['binary'], machine_audit=replay, exact_linked_images=images)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    try:
        result = check(root)
        code = 0
    except BaseException as error:
        result = dict(passed=False, error=repr(error), traceback=traceback.format_exc(),
                      GPU_used=False, model_inference=False, future_grant=False)
        code = 1
    import hashlib
    result['plan_sha256'] = hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()
    (root/'independent-review.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
    raise SystemExit(code)
