# SPDX-License-Identifier: MIT
"""Recompute static build qualification independently; no GPU execution."""
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(root):
    W = root / 'workspace'
    sys.path.insert(0, str(W / 'tools/qualification'))
    driver = load('Q2_build_review_driver', W / 'tools/qualification/q2-feature64-build.py')
    require, sha = driver.require, driver.sha
    require(all(os.environ.get(k) == '-1' for k in ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES']), 'GPU masks required')
    plan = json.loads((root / 'plan.json').read_bytes())
    contract, _ = driver.verify_inputs(W)
    for name, pin in json.loads((root / 'workspace-inputs.json').read_bytes()).items():
        path = driver.local_file(W, name)
        require(path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256'], 'Changed staged source')
    case = json.loads((root / 'build-case-result.json').read_bytes())
    require(type(case['actual_exit_code']) is int and case['actual_exit_code'] == 0 and not case['timed_out'], 'Actual build failed')
    receipt = json.loads((W / 'build/build-receipt.json').read_bytes())
    require(receipt['passed'] is True and receipt['actual_CTests'] == len(driver.TESTS) and
            receipt['actual_new_numerical_compilations'] == 2 and receipt['selected_native_recompiled'] is False and
            receipt['sentinel_linked'] is False and receipt['GPU_used'] is False and receipt['performance_measured'] is False,
            'Incomplete Q2 build evidence')
    journal = json.loads((W / 'build/commands.json').read_bytes())
    expected = ['configure-private', 'Ninja-query-candidate', 'Ninja-query-extraction_sentinel',
        'build-private-and-host-checks', 'CTest-private-host', 'audit-Q2-extraction-and-feature64',
        'configure-component', 'Ninja-component-commands', 'build-component', 'masked-build-info']
    require(journal == receipt['commands'] and [r['label'] for r in journal] == expected and
            all(type(r['actual_exit_code']) is int and r['actual_exit_code'] == 0 and r['error'] is None for r in journal),
            'Actual build command coverage or exit differs')
    driver.common.verify_ctest(W / 'build/private-tests.xml', driver.TESTS)
    audit = json.loads((W / 'build/static-audit.json').read_bytes())
    require(sha(W / 'build/static-audit.json') == receipt['static_audit_sha256'] and receipt['roles'] == audit['roles'], 'Static receipt differs')
    argv = [sys.executable, '-B', W / 'tools/qualification/q2-feature64-images.py', '--output', root / 'independent-static-audit.json']
    objects = []
    for role, row in audit['roles'].items():
        image, obj = Path(row['path']), Path(row['object_path'])
        require(image.resolve().is_relative_to(W) and obj.resolve().is_relative_to(W), 'Numerical artifact escapes workspace')
        argv += ['--' + role + '-image', image, '--' + role + '-object', obj]
        if role != 'native':
            objects.append(obj)
    with (root / 'independent-static.stdout').open('xb') as output, (root / 'independent-static.stderr').open('xb') as errors:
        child = subprocess.run(list(map(str, argv)), stdout=output, stderr=errors, timeout=120)
    require(child.returncode == 0 and json.loads((root / 'independent-static-audit.json').read_bytes()) == audit, 'Independent static audit fails/differs')
    private = W / 'build/private'
    gate = load('Q2_review_compile_gate', W / 'tools/qualification/check-q2-feature64-compile.py')
    gate.check_pair(json.loads((private / 'compile_commands.json').read_bytes()),
                    json.loads((W / 'inputs/native-custody.json').read_bytes()), W, private)
    lines = (private / '.ninja_log').read_text().splitlines()
    require(lines[0] == '# ninja log v7', 'Wrong actual execution log')
    execution = []
    for obj in objects:
        matched = []
        for line in lines[1:]:
            f = line.split('\t')
            require(len(f) == 5, 'Malformed execution row')
            p = Path(f[3]) if Path(f[3]).is_absolute() else private / f[3]
            if p == obj:
                require(all(x.isascii() and x.isdecimal() for x in f[:3]) and int(f[0]) <= int(f[1]) and
                        re.fullmatch('[0-9a-f]{1,16}', f[4]), 'Invalid actual compile fields')
                matched.append(f)
        require(len(matched) == 1, 'Missing/duplicate numerical object execution')
        execution += matched
    from hip_codeobjects import extract_codeobjects
    binary = W / receipt['binary']['path']
    require(sha(binary) == receipt['binary']['sha256'] and binary.stat().st_size == receipt['binary']['bytes'], 'Client changed')
    images = extract_codeobjects(binary, root / 'independent-client-images')
    expected_images = [audit['roles'][r]['image_sha256'] for r in ['native', 'candidate']]
    require(Counter(sha(p) for p in images) == Counter(expected_images) and
            sorted(expected_images) == receipt['linked_image_sha256'], 'Linked image custody differs')
    capture = W / 'build/metadata-capture-disabled'
    require({p.name for p in capture.iterdir()} == {'expected-parent.hsaco', 'expected-candidate.hsaco'}, 'Metadata caused GPU capture')
    for pin in plan['installed_files']:
        path = Path(pin['path'])
        require(path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256'], 'Installed SDK changed')
    driver.verify_inputs(W)
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), actual_CTests=len(driver.TESTS),
        actual_numerical_execution_rows=execution, extraction_instruction_bytes_exact=True,
        unchanged_native_control=True, candidate_client_linked=True, sentinel_linked=False,
        binary_sha256=sha(binary), actual_GPU_qualification=False, performance_measured=False,
        GPU_used=False, model_inference=False, future_grant=False)


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    result = dict(passed=False, GPU_used=False, model_inference=False, future_grant=False)
    try:
        result.update(check(root))
    except BaseException as error:
        result['error'] = repr(error)
        traceback.print_exc()
    with (root / 'independent-review.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))
    raise SystemExit(0 if result['passed'] else 1)
