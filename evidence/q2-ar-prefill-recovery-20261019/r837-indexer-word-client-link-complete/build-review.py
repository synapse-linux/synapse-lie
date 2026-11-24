# SPDX-License-Identifier: MIT
"""Independent frozen-object, actual CTest, compile and full client-image gate."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

read = lambda p:json.loads(p.read_bytes())


def check(root):
    workspace = root/'workspace'
    sys.path.insert(0, str(workspace/'tools/qualification'))
    spec = importlib.util.spec_from_file_location('word_link', workspace/'tools/qualification/indexer-word-operator-link.py')
    link = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(link)
    link.inputs(workspace)
    for name, pin in read(root/'workspace-inputs.json').items():
        path = workspace/name
        assert path.is_file() and not path.is_symlink()
        assert path.stat().st_size == pin['bytes'] and link.sha(path) == pin['sha256'], name
    case = read(root/'build-case-result.json')
    assert type(case['actual_exit_code']) is int and case['actual_exit_code'] == 0 and not case['timed_out']
    out = workspace/'build'
    receipt = read(out/'build-receipt.json')
    assert receipt['passed'] and receipt['actual_CTests'] == 7
    assert receipt['actual_compile_units'] == 22 and receipt['new_numerical_compilations'] == 0
    for field in ['GPU_used', 'model_inference', 'numerical_GPU_qualified', 'performance_measured',
                  'sentinel_linked', 'normal_default_changed', 'future_grant']:
        assert receipt[field] is False, field
    assert link.tests(out/'focused-tests.xml') == 7
    assert link.compiled(out/'client/compile_commands.json', workspace) == receipt['compile_commands']
    journal = read(out/'commands.json')
    assert journal == receipt['journal']
    assert [v['name'] for v in journal] == ['configure', 'compile-host-client', 'focused-CTest', 'masked-build-info']
    assert all(type(v['actual_exit_code']) is int and v['actual_exit_code'] == 0 for v in journal)
    binary = out/'client/lie-indexer-word-qualify'
    assert link.sha(binary) == receipt['binary']['sha256'] and binary.stat().st_size == receipt['binary']['bytes']
    replay = link.inspect(workspace, root/'independent-linked-images')
    for role in replay:
        keys = set(replay[role])-{'embedded_image_paths'}
        assert {k:replay[role][k] for k in keys} == {k:receipt['exact_linked_images'][role][k] for k in keys}
    return dict(passed=True, exact_imported_numerical_objects=True,
        actual_CTests=7, actual_compile_units=22, new_numerical_compilations=0,
        full_images_and_reached_functions_verified=True, independently_replayed_images=replay,
        binary_sha256=receipt['binary']['sha256'], GPU_used=False, model_inference=False,
        numerical_GPU_qualified=False, performance_measured=False, normal_default_changed=False, future_grant=False)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    try:
        result = check(root)
        code = 0
    except BaseException as error:
        result = dict(passed=False, error=repr(error), traceback=traceback.format_exc(),
            GPU_used=False, model_inference=False, future_grant=False)
        code = 1
    result['plan_sha256'] = hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()
    (root/'independent-review.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
    raise SystemExit(code)
