# SPDX-License-Identifier: MIT
"""Build the isolated Q8 qualifier after external owned-window admission.

This driver neither admits a window nor invokes --qualify. It requires all GPU
visibility masks, reuses the exact native object, compiles only private CU/WGP
numerical sources and leaves runtime arrays/loaded-image/timing gates open.
"""
from collections import Counter
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET

from hip_codeobjects import extract_codeobjects

NATIVE_OBJECT = 'a008486bb96e6d2bd78c23a0544632bab937ee44abc78d83fb80687e5ca399fa'
NATIVE_IMAGE = 'c01bc61e12889382d01573c2415f58657a8167df43316b580074cce74658844e'
PRIVATE_SYMBOL = ('_ZN3lie8qwen_hip6vectorL25mul_mat_vec_q8_generic_cuILi1ELb0ELi1ELb0ELb0ELb1ELi1ELb0'
                  'EEEvPKvS4_PKNS_11hip_formats10block_q8_1EPfjjjj')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def local_file(root, name):
    require(type(name) is str and 0 < len(name) < 4096 and
            not any(ord(c) < 32 or ord(c) == 127 for c in name), 'Invalid relative input name')
    path = PurePosixPath(name)
    require(str(path) == name and not path.is_absolute() and '..' not in path.parts and
            not any(v in ('.git', '.aws', '.codex', '.agents') for v in path.parts), 'Unsafe input path')
    target = root / name
    require(not target.is_symlink() and target.resolve().is_relative_to(root), 'Escaped input')
    return target


def verify_inputs(root):
    root = Path(root).resolve()
    path = local_file(root, 'build-contract.json')
    require(path.is_file() and path.stat().st_size <= 65536, 'Missing build contract')
    contract = json.loads(path.read_bytes())
    require(contract.get('schema') == 'lie.q8-generic-cu-build.v1' and
            contract.get('future_grant') is False and contract.get('model_inference') is False and
            contract.get('GPU_masked') is True and contract.get('target') == 'gfx1151', 'Invalid build scope')
    manifest = local_file(root, 'source-inputs.json')
    require(manifest.is_file() and manifest.stat().st_size <= 2 * 1024**2 and
            sha(manifest) == contract.get('source_manifest_sha256'), 'Source manifest differs')
    rows = json.loads(manifest.read_bytes())
    require(type(rows) is dict and 0 < len(rows) <= 1000, 'Invalid source manifest')
    total = 0
    for name, pin in rows.items():
        item = local_file(root, name)
        require(type(pin) is dict and set(pin) == {'bytes', 'sha256'} and
                type(pin['bytes']) is int and 0 <= pin['bytes'] <= 128 * 1024**2 and
                type(pin['sha256']) is str and len(pin['sha256']) == 64 and
                all(c in '0123456789abcdef' for c in pin['sha256']), 'Invalid input pin')
        require(item.is_file() and item.stat().st_size == pin['bytes'] and sha(item) == pin['sha256'],
                'Changed or missing input: ' + name)
        total += pin['bytes']
    require(total <= 32 * 1024**2, 'Build input budget exceeded')
    for role, expected in [('native_object', NATIVE_OBJECT), ('native_image', NATIVE_IMAGE)]:
        name = contract.get(role)
        require(name in rows and rows[name]['sha256'] == expected, 'Wrong selected ' + role)
    require(contract.get('native_custody') in rows, 'Missing original native compiler custody')
    return contract, rows


def verify_ctest(path, expected):
    require(Path(path).is_file() and Path(path).stat().st_size <= 16 * 1024**2, 'Missing or excessive CTest XML')
    tests = ET.parse(path).getroot().findall('testcase')
    require(len(tests) == len(expected) and {t.get('name') for t in tests} == set(expected),
            'Actual CTest coverage differs')
    require(all(t.find(tag) is None for t in tests for tag in ('failure', 'error', 'skipped')),
            'Actual CTest failure or skip')
    return len(tests)


def query_has_guard(text, guard, build):
    """Read an actual Ninja query; the compile guard must be a direct input."""
    require(text.count('\n  input:') == 1 and '\n  outputs:' in text, 'Invalid Ninja query')
    block = text.split('\n  input:', 1)[1].split('\n  outputs:', 1)[0]
    inputs = block.split('\n  validations:', 1)[0].splitlines()[1:]
    names = [line.strip().removeprefix('| ') for line in inputs if not line.strip().startswith('|| ')]
    paths = [Path(name) if Path(name).is_absolute() else build / name for name in names]
    require(paths.count(guard) == 1, 'Numerical object lacks its direct compiler-contract dependency')


class CommandLog:
    """Preserve real child exits and timeouts; never infer success from a log."""
    def __init__(self, root, out):
        self.root, self.out, self.commands = root, out, []

    def run(self, label, argv, cwd=None, extra_env=None, timeout=1200):
        require(not any(row['label'] == label for row in self.commands), 'Duplicate build command label')
        argv = list(map(str, argv))
        cwd = cwd or self.root
        stdout, stderr = self.out / (label + '.stdout'), self.out / (label + '.stderr')
        code, error = None, None
        with stdout.open('xb') as output, stderr.open('xb') as errors:
            try:
                run = subprocess.run(argv, cwd=cwd, stdout=output, stderr=errors,
                    env={**os.environ, 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1',
                         'UBSAN_OPTIONS': 'halt_on_error=1', **(extra_env or {})}, timeout=timeout)
                code = run.returncode
            except (OSError, subprocess.TimeoutExpired) as exc:
                error = type(exc).__name__ + ': ' + str(exc)
        self.commands.append(dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=code,
            error=error, stdout=str(stdout.relative_to(self.root)), stderr=str(stderr.relative_to(self.root))))
        target = self.out / 'commands.json'
        temporary = target.with_suffix('.json.tmp')
        with temporary.open('x') as stream:
            json.dump(self.commands, stream, indent=2)
            stream.write('\n')
        temporary.replace(target)
        require(code == 0 and error is None, 'Build command failed: ' + label)
        print(json.dumps(dict(label=label, actual_exit_code=0)), flush=True)
        return stdout


def build(root):
    contract, inputs = verify_inputs(root)
    require(all(os.environ.get(k) == '-1' for k in
                ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')), 'GPU masks required')
    require(Path(__file__).resolve().parents[2] == root, 'Run the staged driver, not another source tree')
    out = root / 'build'
    out.mkdir(exist_ok=False)
    log = CommandLog(root, out)
    run = log.run
    tools = contract['tools']
    for pin in contract['installed_pins']:
        path = Path(pin['path'])
        require(path.is_absolute() and path.is_file() and path.stat().st_size == pin['bytes'] and
                sha(path) == pin['sha256'], 'Installed SDK/tool pin differs: ' + str(path))
    tool_inventory = {name: dict(path=path, bytes=Path(path).stat().st_size, sha256=sha(path))
                      for name, path in tools.items()}
    (out / 'tool-inventory.json').write_text(json.dumps(tool_inventory, indent=2) + '\n')

    common = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=RelWithDebInfo',
              '-DCMAKE_C_COMPILER=' + tools['cc'], '-DCMAKE_CXX_COMPILER=' + tools['cxx']]
    custody = local_file(root, contract['native_custody'])
    private = out / 'private'
    run('configure-private', [tools['cmake'], '-S', root / 'tools/qualification/q8_generic_cu',
        '-B', private, *common, '-DCMAKE_HIP_COMPILER=' + tools['clang'],
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DLIE_Q8_NATIVE_CUSTODY=' + str(custody),
        '-DLIE_Q8_NATIVE_CUSTODY_SHA256=' + sha(custody)])
    spec = importlib.util.spec_from_file_location('compile_gate', root / 'tools/qualification/check-q8-generic-cu-compile.py')
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    database = json.loads((private / 'compile_commands.json').read_bytes())
    result = gate.check_pair(database, json.loads(custody.read_bytes()), root, private)
    objects = {}
    for role, row in result['targets'].items():
        argv = row['candidate_argv']
        name = Path(argv[argv.index('-o') + 1])
        obj = name if name.is_absolute() else private / name
        text = run('Ninja-query-' + role, [tools['ninja'], '-C', private, '-t', 'query', obj.relative_to(private)])
        query_has_guard(text.read_text(), private / 'generic-cu-compile-contract.json', private)
        objects[role] = obj
    numerical = [row for row in database if Path(row['file']).suffix == '.hip']
    require(len(numerical) == 2 and all(Path(row['file']) == root / 'tools/qualification/q8-generic-cu-probe.hip'
                                      for row in numerical), 'Unexpected numerical compilation')
    run('build-private-and-host-checks', [tools['cmake'], '--build', private, '--parallel', '2'])
    run('CTest-private-host', [tools['ctest'], '--test-dir', private, '--output-on-failure',
                              '--output-junit', out / 'private-tests.xml'])
    private_tests = ['q8-generic-cu-build-driver', 'amdgpu-function-descriptor-reader', 'q8-generic-cu-image-contracts',
        'q8-generic-cu-native-custody', 'q8-generic-cu-command-contracts', 'q8-generic-cu-composition']
    private_tests += ['q8-generic-cu-' + kind + '-' + mode
                      for mode in ['plain', 'sanitized'] for kind in ['entry', 'reference', 'data']]
    count = verify_ctest(out / 'private-tests.xml', private_tests)
    images = {}
    for role, obj in objects.items():
        found = extract_codeobjects(obj, out / ('images-' + role))
        require(len(found) == 1, 'Private object must contain one image')
        images[role] = found[0]
    native = local_file(root, contract['native_object'])
    native_image = local_file(root, contract['native_image'])
    static = out / 'static-audit.json'
    run('audit-extraction-and-CU-images', [sys.executable, '-B', root / 'tools/qualification/q8-generic-cu-images.py',
        '--native-image', native_image, '--native-object', native,
        '--wgp-image', images['extraction_sentinel'], '--wgp-object', objects['extraction_sentinel'],
        '--cu-image', images['candidate'], '--cu-object', objects['candidate'], '--output', static])
    audit = json.loads(static.read_bytes())
    require(audit['passed'], 'Static extraction audit failed')
    component = out / 'component'
    run('configure-component', [tools['cmake'], '-S', root / 'tools/qualification/q8_generic_cu_component',
        '-B', component, *common, '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
        '-DLIE_NATIVE_OBJECT=' + str(native), '-DLIE_NATIVE_OBJECT_SHA256=' + sha(native),
        '-DLIE_CANDIDATE_OBJECT=' + str(objects['candidate']),
        '-DLIE_CANDIDATE_OBJECT_SHA256=' + sha(objects['candidate']),
        '-DLIE_Q8_STATIC_AUDIT=' + str(static), '-DLIE_Q8_STATIC_AUDIT_SHA256=' + sha(static),
        '-DLIE_GENERIC_Q8_CU_SYMBOL=' + PRIVATE_SYMBOL])
    link = run('Ninja-component-commands', [tools['ninja'], '-C', component, '-t', 'commands', 'lie-q8-generic-cu-qualify'])
    rows = [shlex.split(line) for line in link.read_text().splitlines() if line.strip()]
    matched = [row for row in rows if str(native) in row and str(objects['candidate']) in row]
    require(len(matched) == 1 and all(str(objects['extraction_sentinel']) not in row for row in rows),
            'Actual component command must link native/CU only')
    component_db = json.loads((component / 'compile_commands.json').read_bytes())
    require(len(component_db) == 4 and all(Path(row['file']).suffix in ('.c', '.cpp') for row in component_db),
            'Component must compile only its two C17 and two host C++ sources')
    run('build-component', [tools['cmake'], '--build', component, '--parallel', '2'])
    binary = component / 'lie-q8-generic-cu-qualify'
    embedded = extract_codeobjects(binary, out / 'images-client')
    require(Counter(sha(p) for p in embedded) == Counter([sha(native_image), sha(images['candidate'])]),
            'Linked client images differ; sentinel or unaccounted image may be present')
    capture = out / 'metadata-capture-disabled'
    capture.mkdir()
    for role, source in [('parent', native_image), ('candidate', images['candidate'])]:
        (capture / ('expected-' + role + '.hsaco')).write_bytes(source.read_bytes())
    info = run('masked-build-info', [binary, '--build-info'], extra_env={'LIE_DIAG_CODEOBJECT_DIRECTORY': str(capture)})
    require(json.loads(info.read_text()) == dict(operator='generic-q8-cu-mode', target='gfx1151', wave=32,
        numerical_pairs=90, full_FP64_rows=204408, graphs=21, changed_input_graph_replays=27,
        timing_rows=168, array_records=594, model_inference=False, performance_qualified=False), 'Wrong build-info')
    require({p.name for p in capture.iterdir()} == {'expected-parent.hsaco', 'expected-candidate.hsaco'},
            'Metadata-only command attempted image capture')
    review = out / 'review'
    run('configure-reader', [tools['cmake'], '-S', root / 'tools/qualification/q8_generic_cu_review',
                             '-B', review, *common])
    run('build-reader', [tools['cmake'], '--build', review, '--parallel', '2'])
    run('CTest-independent-reader', [tools['ctest'], '--test-dir', review, '--output-on-failure',
                                    '--output-junit', out / 'review-tests.xml'])
    count += verify_ctest(out / 'review-tests.xml', ['q8-cu-transcript-mutants', 'q8-native-command-mutants',
                         'q8-candidate-compile-command-mutants', 'q8-cu-complete-archive-mutants'])
    # Compilation and tests may not silently mutate any retained input.
    verify_inputs(root)
    receipt = dict(passed=True, actual_CTests=count, commands=log.commands, GPU_masked=True,
        source_manifest_sha256=contract['source_manifest_sha256'], static_audit_sha256=sha(static),
        binary=dict(path=str(binary.relative_to(root)), bytes=binary.stat().st_size, sha256=sha(binary)),
        roles=audit['roles'], actual_new_numerical_compilations=2, selected_native_recompiled=False,
        linked_image_sha256=sorted(sha(p) for p in embedded), sentinel_linked=False,
        numerical_arrays_or_graphs_qualified=False, loaded_images_verified=False,
        performance_measured=False, model_inference=False, future_grant=False)
    (out / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check-inputs', action='store_true')
    modes.add_argument('--build', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.check_inputs:
        _, rows = verify_inputs(root)
        print(json.dumps(dict(passed=True, input_files=len(rows), input_bytes=sum(p['bytes'] for p in rows.values()),
                              compiler_invoked=False, GPU_used=False, future_grant=False)))
    else:
        build(root)


if __name__ == '__main__':
    main()
