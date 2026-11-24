# SPDX-License-Identifier: MIT
"""Independent source/compile/CTest/full-image audit of the masked build."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import traceback

read = lambda p:json.loads(p.read_bytes())


def check(root):
    workspace = root/'workspace'
    sys.path.insert(0, str(workspace/'tools/qualification'))
    spec = importlib.util.spec_from_file_location('word_build', workspace/'tools/qualification/indexer-word-build.py')
    build = importlib.util.module_from_spec(spec);spec.loader.exec_module(build)
    contract = build.inputs(workspace)
    for name, pin in read(root/'workspace-inputs.json').items():
        p = workspace/name
        assert p.is_file() and not p.is_symlink() and p.stat().st_size == pin['bytes'] and build.sha(p) == pin['sha256'], name
    case = read(root/'build-case-result.json')
    assert type(case['actual_exit_code']) is int and case['actual_exit_code'] == 0 and not case['timed_out']
    out = workspace/'build'
    receipt = read(out/'build-receipt.json')
    assert receipt['passed'] is True and receipt['actual_private_HIP_compilations'] == 2
    assert receipt['selected_native_compilations'] == 0 and receipt['actual_CTests'] == 7
    assert receipt['GPU_masked'] is True and receipt['GPU_used'] is False
    assert receipt['numerical_GPU_qualified'] is False and receipt['performance_measured'] is False
    assert receipt['client_linked'] is False and receipt['sentinel_linked'] is False
    assert receipt['normal_default_changed'] is False and receipt['future_grant'] is False
    assert receipt['contract'] == contract
    assert receipt['source_manifest_sha256'] == build.sha(workspace/'source-inputs.json')
    assert build.tests(out/'private-tests.xml') == 7
    assert build.commands(out/'private/compile_commands.json') == receipt['actual_compile_commands']
    journal = read(out/'commands.json')
    assert journal == receipt['journal']
    assert [r['name'] for r in journal] == ['configure', 'compile', 'CTest', 'static-audit']
    assert all(type(r['actual_exit_code']) is int and r['actual_exit_code'] == 0 and r['timed_out'] is False for r in journal)
    destination = root/'independent-numerical-images'
    argv = [sys.executable, '-B', str(workspace/'tools/qualification/indexer-word-audit.py'),
        '--native-image', str(workspace/'inputs/native.hsaco'), '--sentinel-object', str(out/'sentinel.o'),
        '--candidate-object', str(out/'candidate.o'), '--contract', str(workspace/'input-contract.json'),
        '--output', str(destination)]
    result = subprocess.run(argv, cwd=workspace, capture_output=True, text=True, timeout=120)
    (root/'independent-audit.stdout').write_text(result.stdout)
    (root/'independent-audit.stderr').write_text(result.stderr)
    assert result.returncode == 0, result.stderr
    replay = read(destination/'ISA-audit.json')
    assert replay == receipt['static_audit'] and replay['passed']
    return dict(passed=True, GPU_used=False, model_inference=False,
        actual_private_HIP_compilations=2, selected_native_compilations=0, actual_CTests=7,
        independent_static_audit_identical=True, numerical_GPU_qualified=False,
        performance_measured=False, normal_default_changed=False, future_grant=False,
        static_audit=replay, source_manifest_sha256=receipt['source_manifest_sha256'])


if __name__ == '__main__':
    root = Path(sys.argv[1])
    try:out = check(root);code = 0
    except BaseException as exc:
        out = dict(passed=False, error=repr(exc), traceback=traceback.format_exc(),
                   GPU_used=False, model_inference=False, future_grant=False);code = 1
    out['plan_sha256'] = hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()
    (root/'independent-review.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(code)
