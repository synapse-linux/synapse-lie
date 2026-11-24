# SPDX-License-Identifier: MIT
"""Recompute actual Q8 build evidence in a separate masked process.

This is static/build review only. Numerical arrays, graph execution, actual
loaded images and timings require the later operator window.
"""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import traceback

LABELS = ['configure-private', 'Ninja-query-candidate', 'Ninja-query-extraction_sentinel',
    'build-private-and-host-checks', 'CTest-private-host', 'audit-extraction-and-CU-images',
    'configure-component', 'Ninja-component-commands', 'build-component', 'masked-build-info',
    'configure-reader', 'build-reader', 'CTest-independent-reader']
NATIVE_OBJECT = 'a008486bb96e6d2bd78c23a0544632bab937ee44abc78d83fb80687e5ca399fa'
NATIVE_IMAGE = 'c01bc61e12889382d01573c2415f58657a8167df43316b580074cce74658844e'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 4 * 1024**2,
            'Missing or excessive actual build evidence: ' + str(path))
    return json.loads(path.read_bytes())


def commands(rows):
    require(type(rows) is list and len(rows) == len(LABELS) and all(type(r) is dict for r in rows),
            'Incomplete actual build command journal')
    require([row.get('label') for row in rows] == LABELS, 'Actual command order/coverage differs')
    require(all(type(row.get('actual_exit_code')) is int and row['actual_exit_code'] == 0 and
                row.get('error') is None and type(row.get('argv')) is list and row['argv'] and
                all(type(a) is str for a in row['argv']) for row in rows), 'Actual command failure or invalid types')


def compiled_objects(text, build, expected):
    lines = text.splitlines()
    require(lines and lines[0] == '# ninja log v7', 'Missing actual Ninja-v7 execution log')
    matches = {str(p): [] for p in expected}
    for line in lines[1:]:
        fields = line.split('\t')
        require(len(fields) == 5, 'Malformed actual Ninja execution row')
        start, end, stamp, name, digest = fields
        path = Path(name) if Path(name).is_absolute() else build / name
        if str(path) in matches:
            require(all(v.isascii() and v.isdecimal() for v in (start, end, stamp)) and
                    int(start) <= int(end) and int(stamp) > 0 and re.fullmatch('[0-9a-f]{1,16}', digest),
                    'Invalid actual private-object Ninja execution fields')
            matches[str(path)].append(dict(start_ms=int(start), end_ms=int(end),
                object_mtime_ns=int(stamp), command_hash=digest, object_path=str(path)))
    require(all(len(rows) == 1 for rows in matches.values()), 'Private numerical objects lack unique execution rows')
    return [rows[0] for rows in matches.values()]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(root):
    root = Path(root).resolve()
    W = root / 'workspace'
    plan, status = read(root / 'plan.json'), read(root / 'build-case-result.json')
    require(plan['GPU_masked'] is True and type(status['actual_exit_code']) is int and
            status['actual_exit_code'] == 0 and status['timed_out'] is False, 'Actual masked build did not complete')
    manifest = read(root / 'workspace-inputs.json')
    require(0 < len(manifest) <= 1000, 'Invalid actual workspace inventory')
    for name, pin in manifest.items():
        path = W / name
        require(path.resolve().is_relative_to(W) and path.is_file() and not path.is_symlink() and
                path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256'], 'Changed staged input: ' + name)
    sys.path.insert(0, str(W / 'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    driver = load('qualified_q8_build_driver', W / 'tools/qualification/q8-generic-cu-build.py')
    contract, _ = driver.verify_inputs(W)
    receipt = read(W / 'build/build-receipt.json')
    require(receipt['passed'] is True and receipt['actual_CTests'] == 16 and
            receipt['actual_new_numerical_compilations'] == 2 and receipt['selected_native_recompiled'] is False and
            receipt['sentinel_linked'] is False and receipt['performance_measured'] is False and
            receipt['model_inference'] is False, 'Incomplete actual Q8 build receipt')
    require(receipt['source_manifest_sha256'] == contract['source_manifest_sha256'],
            'Build receipt refers to another source inventory')
    journal = read(W / 'build/commands.json')
    commands(journal)
    require(journal == receipt['commands'], 'Command journal differs from build receipt')
    for row in journal:
        for kind in ['stdout', 'stderr']:
            file = driver.local_file(W, row[kind])
            require(file.is_file() and file.stat().st_size <= 64 * 1024**2, 'Missing actual command output')
    private_names = ['q8-generic-cu-build-driver', 'amdgpu-function-descriptor-reader',
        'q8-generic-cu-image-contracts', 'q8-generic-cu-native-custody', 'q8-generic-cu-command-contracts',
        'q8-generic-cu-composition']
    private_names += ['q8-generic-cu-' + kind + '-' + mode for mode in ['plain', 'sanitized']
                     for kind in ['entry', 'reference', 'data']]
    driver.verify_ctest(W / 'build/private-tests.xml', private_names)
    driver.verify_ctest(W / 'build/review-tests.xml', ['q8-cu-transcript-mutants', 'q8-native-command-mutants',
        'q8-candidate-compile-command-mutants', 'q8-cu-complete-archive-mutants'])
    static = read(W / 'build/static-audit.json')
    require(sha(W / 'build/static-audit.json') == receipt['static_audit_sha256'] and static['passed'] is True,
            'Static audit differs from receipt')
    require(receipt['roles'] == static['roles'], 'Build receipt numerical roles differ from actual static audit')
    audit_output = root / 'independent-static-audit.json'
    argv = [sys.executable, '-B', W / 'tools/qualification/q8-generic-cu-images.py', '--output', audit_output]
    for role, arg in [('native', 'native'), ('WGP_sentinel', 'wgp'), ('CU_candidate', 'cu')]:
        row = static['roles'][role]
        path, obj = Path(row['path']), Path(row['object_path'])
        require(path.resolve().is_relative_to(W) and obj.resolve().is_relative_to(W), 'Unowned numerical artifact')
        argv += ['--' + arg + '-image', path, '--' + arg + '-object', obj]
    with (root / 'independent-static.stdout').open('xb') as out, (root / 'independent-static.stderr').open('xb') as err:
        result = subprocess.run(list(map(str, argv)), stdout=out, stderr=err, timeout=120)
    require(result.returncode == 0 and read(audit_output) == static, 'Independent static audit differs or fails')
    require(static['roles']['native']['object_sha256'] == NATIVE_OBJECT and
            static['roles']['native']['image_sha256'] == NATIVE_IMAGE, 'Wrong original native control')
    expected_objects = [Path(static['roles'][role]['object_path']) for role in ['WGP_sentinel', 'CU_candidate']]
    actual_compiles = compiled_objects((W / 'build/private/.ninja_log').read_text(), W / 'build/private', expected_objects)
    require(receipt['binary']['path'] == 'build/component/lie-q8-generic-cu-qualify', 'Unexpected component binary path')
    binary = driver.local_file(W, receipt['binary']['path'])
    require(binary.stat().st_size == receipt['binary']['bytes'] and sha(binary) == receipt['binary']['sha256'],
            'Component binary differs')
    images = extract_codeobjects(binary, root / 'independent-client-images')
    expected = [NATIVE_IMAGE, static['roles']['CU_candidate']['image_sha256']]
    require(Counter(sha(path) for path in images) == Counter(expected) and
            sorted(expected) == receipt['linked_image_sha256'], 'Linked image custody differs')
    capture = W / 'build/metadata-capture-disabled'
    require({p.name for p in capture.iterdir()} == {'expected-parent.hsaco', 'expected-candidate.hsaco'},
            'Metadata-only preflight performed capture')
    for role, digest in [('parent', NATIVE_IMAGE), ('candidate', expected[1])]:
        require(sha(capture / ('expected-' + role + '.hsaco')) == digest, 'Wrong metadata preflight input')
    info = read(W / 'build/masked-build-info.stdout')
    require(info == dict(operator='generic-q8-cu-mode', target='gfx1151', wave=32,
        numerical_pairs=90, full_FP64_rows=204408, graphs=21, changed_input_graph_replays=27,
        timing_rows=168, array_records=594, model_inference=False, performance_qualified=False),
        'Actual component build-info differs')
    driver.verify_inputs(W)
    for pin in plan['installed_files']:
        require(Path(pin['path']).stat().st_size == pin['bytes'] and sha(pin['path']) == pin['sha256'], 'SDK/tool changed')
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), actual_CTests=16,
        actual_new_numerical_compilations=2, actual_private_execution_rows=actual_compiles,
        actual_native_WGP_CU_static_audit=True, unchanged_selected_native_object=True,
        binary_sha256=sha(binary), binary_images_verified=True, sentinel_linked=False,
        GPU_used=False, actual_device_arrays_graphs_loaded_images_or_timing=False,
        model_inference=False, normal_artifact_promoted=False, future_grant=False)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    result = dict(passed=False, plan_sha256=sha(root / 'plan.json'), GPU_used=False, future_grant=False)
    try:
        result.update(check(root))
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    with (root / 'independent-review.json').open('x') as output:
        json.dump(result, output, indent=2); output.write('\n')
    print(json.dumps(dict(passed=result['passed'], error=result.get('error'))))
    raise SystemExit(0 if result['passed'] else 1)
