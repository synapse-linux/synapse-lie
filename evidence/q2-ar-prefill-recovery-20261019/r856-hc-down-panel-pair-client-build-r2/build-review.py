# SPDX-License-Identifier: MIT
"""Independently recheck actual HC fixture link, CTest and complete images."""
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def check(root):
    workspace = root/'workspace'
    spec = importlib.util.spec_from_file_location('hc_component_build', workspace/'build-hc-panel-component.py')
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    contract = build.inputs(workspace)
    case = build.read(root/'build-case-result.json')
    assert case['actual_exit_code'] == 0 and not case['timed_out'] and case['GPU_masked']
    output = workspace/'build'
    result = build.read(output/'build-receipt.json')
    fixed = dict(passed=True, GPU_masked=True, GPU_used=False, model_inference=False,
        numerical_translation_units_compiled=0, fixture_HIP_translation_units_compiled=2,
        C17_translation_units_compiled=3, actual_CTests=1, client_linked=True,
        numerical_GPU_qualified=False, performance_measured=False,
        normal_default_changed=False, future_grant=False)
    for key, value in fixed.items():
        assert type(result[key]) is type(value) and result[key] == value, key
    assert result['contract'] == contract
    assert build.tests(output/'component-tests.xml') == 1
    assert build.commands(output/'component/compile_commands.json', workspace) == result['actual_compile_commands']
    journal = build.read(output/'commands.json')
    assert journal == result['journal']
    assert [row['name'] for row in journal] == ['configure', 'compile', 'CTest', 'build-info']
    assert all(row['actual_exit_code'] == 0 and not row['timed_out'] for row in journal)
    binary = workspace/result['binary']['path']
    assert build.sha(binary) == result['binary']['sha256']
    assert binary.stat().st_size == result['binary']['bytes']
    replay = build.linked_images(workspace, binary, root/'independent-linked-images', contract)
    for role in ['parent', 'candidate']:
        for key in ['expected_image_sha256', 'expected_image_bytes', 'reached_symbol',
                    'function_sha256', 'function_bytes']:
            assert replay[role][key] == result['exact_linked_images'][role][key], key
    assert build.read(output/'build-info.stdout') == result['binary']['build_info']
    return dict(**fixed, actual_complete_images_reverified=True,
                imported_numerical_objects_unchanged=True, binary=result['binary'],
                function_symbols=contract['function_symbols'], exact_linked_images=replay)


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
