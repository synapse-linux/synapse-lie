# SPDX-License-Identifier: MIT
"""Build private Q2 geometry plus an unlinked extraction sentinel, GPU masked."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import shlex
import sys
from hip_codeobjects import extract_codeobjects


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = load('qualified_build_primitives', Path(__file__).with_name('q8-generic-cu-build.py'))
require, sha, local_file = common.require, common.sha, common.local_file
TESTS = ['q2-feature64-plan-normal', 'q2-feature64-plan-sanitized', 'q2-feature64-composition',
         'q2-feature64-review', 'q2-fixed-surface-review', 'q2-palette-stage-review',
         'q2-compact-code-stage-review', 'q2-feature64-build-contracts']


def verify_inputs(root):
    contract = json.loads((root / 'build-contract.json').read_bytes())
    require(contract['schema'] == 'lie.q2-feature64-build.v1' and contract['GPU_masked'] is True and
            contract['model_inference'] is False and contract['future_grant'] is False, 'Invalid build scope')
    manifest = root / 'source-inputs.json'
    require(sha(manifest) == contract['source_manifest_sha256'], 'Source inventory differs')
    rows = json.loads(manifest.read_bytes())
    require(type(rows) is dict and 0 < len(rows) <= 1000, 'Invalid source inventory')
    for name, pin in rows.items():
        p = local_file(root, name)
        require(p.is_file() and p.stat().st_size == pin['bytes'] and sha(p) == pin['sha256'], 'Changed input: ' + name)
    require(sum(r['bytes'] for r in rows.values()) <= 32 * 1024**2, 'Input budget exceeded')
    require(sha(root / 'inputs/native-routed.hip.o') == 'be291ca879cffc8b770b0c83888bb29ec3ce9cd054c225c576629e2a028b5c4c', 'Wrong native object')
    require(sha(root / 'inputs/native-routed.hsaco') == '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0', 'Wrong native image')
    return contract, rows


def build(root):
    contract, _ = verify_inputs(root)
    require(Path(__file__).resolve().parents[2] == root, 'Run the staged source')
    require(all(os.environ.get(k) == '-1' for k in ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES']), 'GPU masks required')
    for pin in contract['installed_pins']:
        p = Path(pin['path'])
        require(p.is_file() and p.stat().st_size == pin['bytes'] and sha(p) == pin['sha256'], 'SDK pin changed')
    out = root / 'build'
    out.mkdir(exist_ok=False)
    log = common.CommandLog(root, out)
    run, tools = log.run, contract['tools']
    private = out / 'private'
    flags = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=RelWithDebInfo',
             '-DCMAKE_C_COMPILER=' + tools['cc'], '-DCMAKE_CXX_COMPILER=' + tools['cxx']]
    custody = root / 'inputs/native-custody.json'
    run('configure-private', [tools['cmake'], '-S', root / 'tools/qualification/q2_feature64_build', '-B', private,
        *flags, '-DCMAKE_HIP_COMPILER=' + tools['clang'], '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
        '-DLIE_NATIVE_CUSTODY_SHA256=' + sha(custody)])
    gate = load('Q2_compile_guard', root / 'tools/qualification/check-q2-feature64-compile.py')
    database = json.loads((private / 'compile_commands.json').read_bytes())
    checked = gate.check_pair(database, json.loads(custody.read_bytes()), root, private)
    objects = {}
    for role, item in checked['targets'].items():
        args = item['candidate_argv']
        p = Path(args[args.index('-o') + 1])
        obj = p if p.is_absolute() else private / p
        query = run('Ninja-query-' + role, [tools['ninja'], '-C', private, '-t', 'query', obj.relative_to(private)])
        common.query_has_guard(query.read_text(), private / 'compile-contract.json', private)
        objects[role] = obj
    run('build-private-and-host-checks', [tools['cmake'], '--build', private, '--parallel', '2'])
    run('CTest-private-host', [tools['ctest'], '--test-dir', private, '--output-on-failure', '--output-junit', out / 'private-tests.xml'])
    count = common.verify_ctest(out / 'private-tests.xml', TESTS)
    images = {}
    for role, obj in objects.items():
        paths = extract_codeobjects(obj, out / ('images-' + role))
        require(len(paths) == 1, 'Expected one image per private object')
        images[role] = paths[0]
    static = out / 'static-audit.json'
    argv = [sys.executable, '-B', root / 'tools/qualification/q2-feature64-images.py', '--output', static]
    for role, obj, image in [('native', root / 'inputs/native-routed.hip.o', root / 'inputs/native-routed.hsaco'),
                             ('sentinel', objects['extraction_sentinel'], images['extraction_sentinel']),
                             ('candidate', objects['candidate'], images['candidate'])]:
        argv += ['--' + role + '-object', obj, '--' + role + '-image', image]
    run('audit-Q2-extraction-and-feature64', argv)
    audit = json.loads(static.read_bytes())
    require(audit['passed'], 'Static extraction proof failed')
    native = root / 'inputs/native-routed.hip.o'
    component = out / 'component'
    args = [tools['cmake'], '-S', root / 'tools/qualification/q2_feature64_component', '-B', component, *flags,
            '-DLIE_STATIC_AUDIT=' + str(static), '-DLIE_STATIC_AUDIT_SHA256=' + sha(static),
            '-DLIE_GENERATED_FIXTURE=' + str(private / 'q2-feature64-gpu.cpp')]
    for role, obj in [('NATIVE', native), ('CANDIDATE', objects['candidate'])]:
        args += ['-DLIE_' + role + '_OBJECT=' + str(obj), '-DLIE_' + role + '_OBJECT_SHA256=' + sha(obj)]
    run('configure-component', args)
    commands = run('Ninja-component-commands', [tools['ninja'], '-C', component, '-t', 'commands', 'lie-q2-feature64-qualify'])
    rows = [shlex.split(line) for line in commands.read_text().splitlines() if line.strip()]
    require(len([r for r in rows if str(native) in r and str(objects['candidate']) in r]) == 1 and
            all(str(objects['extraction_sentinel']) not in r for r in rows), 'Sentinel linked or native missing')
    cdb = json.loads((component / 'compile_commands.json').read_bytes())
    require(len(cdb) == 3 and all(Path(r['file']).suffix in ('.cpp', '.c') for r in cdb), 'Numerical control recompiled')
    run('build-component', [tools['cmake'], '--build', component, '--parallel', '2'])
    binary = component / 'lie-q2-feature64-qualify'
    linked = extract_codeobjects(binary, out / 'linked-images')
    expected = [sha(root / 'inputs/native-routed.hsaco'), sha(images['candidate'])]
    require(Counter(sha(p) for p in linked) == Counter(expected), 'Linked images differ or sentinel present')
    capture = out / 'metadata-capture-disabled'
    capture.mkdir()
    for role, p in [('parent', root / 'inputs/native-routed.hsaco'), ('candidate', images['candidate'])]:
        (capture / ('expected-' + role + '.hsaco')).write_bytes(p.read_bytes())
    info = run('masked-build-info', [binary, '--build-info'], extra_env={'LIE_DIAG_CODEOBJECT_DIRECTORY': str(capture)})
    require(json.loads(info.read_bytes()) == dict(synthetic=True, model_inference=False, target='gfx1151',
        operator='q2-feature64', timing_conditioning_calls=2, timing_repeats=8, performance_assessed=False), 'Wrong metadata-only client')
    require(len(list(capture.iterdir())) == 2, 'Metadata-only preflight loaded the GPU')
    verify_inputs(root)
    receipt = dict(passed=True, actual_CTests=count, actual_new_numerical_compilations=2,
        selected_native_recompiled=False, sentinel_linked=False, source_manifest_sha256=contract['source_manifest_sha256'],
        static_audit_sha256=sha(static), roles=audit['roles'], commands=log.commands,
        binary=dict(path=str(binary.relative_to(root)), bytes=binary.stat().st_size, sha256=sha(binary)),
        linked_image_sha256=sorted(expected), GPU_masked=True, GPU_used=False,
        numerical_arrays_or_graphs_qualified=False, loaded_images_verified=False,
        performance_measured=False, model_inference=False, future_grant=False)
    (out / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--check-inputs', action='store_true')
    a = p.parse_args()
    root = a.root.resolve()
    if a.check_inputs:
        _, rows = verify_inputs(root)
        print(json.dumps(dict(passed=True, files=len(rows), GPU_used=False)))
    else:
        build(root)
