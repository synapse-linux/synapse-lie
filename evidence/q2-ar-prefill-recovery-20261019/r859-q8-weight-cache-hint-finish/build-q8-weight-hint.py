# SPDX-License-Identifier: MIT
"""Actual original-Q8 numerical build, full audit and imported-object client."""
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET

NUMERICAL_TESTS = {f'q8-weight-hint-loads-{hint}-{mode}' for hint in [0, 1]
                   for mode in ['normal', 'sanitized']} | {
                   'q8-weight-hint-entry-normal', 'q8-weight-hint-entry-sanitized'}
COMPONENT_TESTS = {'q8-subwave-reader', 'q8-original-array-reader',
                   'q8-weight-hint-reader', 'q8-weight-hint-composed-dispatch',
                   'q8-subwave-client-CLI', 'q8-subwave-graph-normal',
                   'q8-subwave-graph-sanitized', 'q8-weight-hint-entry-normal',
                   'q8-weight-hint-entry-sanitized'}


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def inputs(root):
    for name, row in read(root.parent/'workspace-inputs.json').items():
        path = root/name
        assert path.is_file() and not path.is_symlink(), name
        assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], name
    assert sha(root/'inputs/selected-cu.hsaco') == 'd7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c'


def tests(path, expected):
    rows = ET.parse(path).getroot().findall('.//testcase')
    assert len(rows) == len(expected) and {row.get('name') for row in rows} == expected
    assert all(row.get('status', 'run') == 'run' and not any(
        row.find(tag) is not None for tag in ['failure', 'error', 'skipped']) for row in rows)
    return len(rows)


def compiled(path, kind):
    rows = read(path)
    expected = ({'q8-cu-mode-probe.hip': 1, 'q8-weight-cache-hint-probe.hip': 1,
        'test-q8-weight-cache-hint-loads.c': 4, 'q8-weight-cache-hint-host-adapter.c': 4,
        'test_qwen_q8_compact_scale_binding.cpp': 2, 'qwen_vector.c': 2}
        if kind == 'numerical' else {'q8-weight-cache-hint-client.cpp': 1,
        'capture-loaded-main.cpp': 1, 'qwen_vector.c': 5,
        'test-q8-subwave-pairs-graph.c': 2, 'test_qwen_q8_compact_scale_binding.cpp': 2})
    assert collections.Counter(Path(row['file']).name for row in rows) == expected
    counts = collections.Counter()
    for row in rows:
        source = Path(row['file'])
        argv = shlex.split(row['command']) if 'command' in row else row['arguments']
        hip = any(argv[i:i+2] == ['-x', 'hip'] for i in range(len(argv)-1)) or '-xhip' in argv
        if source.suffix == '.hip':
            hip = True
        language = 'HIP' if hip else 'C17' if source.suffix == '.c' else 'CXX20'
        counts[language] += 1
        assert ('-std=c17' if language == 'C17' else '-std=c++20') in argv
        assert argv[0] == ('/opt/rocm/llvm/bin/clang' if language == 'C17' else '/opt/rocm/llvm/bin/clang++')
        if hip:
            assert '--offload-arch=gfx1151' in argv
            if kind == 'numerical':
                assert {'-O3', '-g', '-ffast-math', '-fno-finite-math-only', '-mcumode', '-save-temps=obj'}.issubset(argv)
            else:
                assert '-fno-fast-math' in argv and '-ffp-contract=off' in argv
    assert counts == (dict(HIP=2, C17=10, CXX20=2) if kind == 'numerical'
                      else dict(HIP=2, C17=7, CXX20=2))
    return dict(census=dict(counts), commands=rows)


def exact_linked_images(root, binary, audit, audit_root, destination):
    sys.path.insert(0, str(root/'tools/qualification'))
    from hip_codeobjects import verify_expected_codeobjects
    source = module('actual_q8_hint_auditor_constants', root/'tools/qualification/q8-weight-cache-hint-audit.py')
    roles = {}
    for role, name, symbol in [('parent', 'control', source.NATIVE), ('candidate', 'candidate', source.CANDIDATE)]:
        image = audit_root/(name+'-images/co00.hsaco')
        assert sha(image) == audit['roles'][name]['image_sha256']
        roles[role] = dict(path=str(image), symbol=symbol,
                           function_sha256=audit['roles'][name]['ISA']['code_sha256'])
    return verify_expected_codeobjects(binary, destination, roles)


def build(root):
    root = Path(root).resolve()
    assert all(os.environ.get(key) == '-1' for key in
               ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
    inputs(root)
    output = root/'build'
    output.mkdir(exist_ok=False)
    journal = []

    def run(name, argv, timeout=900):
        code, timed_out = None, False
        with (output/(name+'.stdout')).open('xb') as out, (output/(name+'.stderr')).open('xb') as err:
            try:
                code = subprocess.run(argv, cwd=root, stdout=out, stderr=err, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                timed_out = True
        journal.append(dict(name=name, argv=argv, actual_exit_code=code, timed_out=timed_out))
        (output/'commands.json').write_text(json.dumps(journal, indent=2)+'\n')
        if timed_out:
            raise TimeoutError('Owned Q8 build command timed out: '+name)
        if code:
            raise SystemExit(code)

    common = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
        '-DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang', '-DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++', '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm',
        '-DCMAKE_HIP_EXTENSIONS=OFF', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DPython3_EXECUTABLE=/usr/bin/python3']
    numeric = output/'numerical'
    run('numerical-configure', ['/usr/bin/cmake', '-S', str(root/'tools/qualification/q8_weight_cache_hint'),
        '-B', str(numeric), *common, '-DCMAKE_HIP_FLAGS=-save-temps=obj',
        '-DLIE_Q8_HINT_READELF=/opt/rocm/llvm/bin/llvm-readelf',
        '-DLIE_Q8_HINT_OBJDUMP=/opt/rocm/llvm/bin/llvm-objdump',
        '-DLIE_Q8_HINT_SELECTED_CONTROL_IMAGE='+str(root/'inputs/selected-cu.hsaco')])
    # Reuse the two immutable objects and six real test executables compiled
    # in R858. The failed original scope remains unchanged; no kernel rebuild.
    reuse = read(root/'reused-numerical-inputs.json')
    assert reuse['original_scope_failed'] and reuse['compiled_objects_verified']
    for name, record in reuse['imports'].items():
        assert sha(root/name) == record['sha256'], name
    for name in NUMERICAL_TESTS:
        source = root/'inputs/numerical-tests'/name
        destination = numeric/name
        import shutil
        shutil.copyfile(source, destination)
        destination.chmod(0o500)
        assert sha(destination) == sha(source)
    run('numerical-audit', [sys.executable, '-B', str(root/'tools/qualification/q8-weight-cache-hint-audit.py'),
        '--reference', str(root/'inputs/selected-cu.hsaco'),
        '--control-object', str(root/'inputs/control.o'), '--candidate-object', str(root/'inputs/candidate.o'),
        '--readelf', '/opt/rocm/llvm/bin/llvm-readelf', '--objdump', '/opt/rocm/llvm/bin/llvm-objdump',
        '--output', str(numeric/'machine-audit')], 300)
    run('numerical-CTest', ['/usr/bin/ctest', '--test-dir', str(numeric), '--output-on-failure',
        '--output-junit', str(output/'numerical-tests.xml')], 600)
    tests(output/'numerical-tests.xml', NUMERICAL_TESTS)
    numerical_commands = compiled(root/'inputs/original-numerical-compile-commands.json', 'numerical')
    audit_root = numeric/'machine-audit'
    audit = read(audit_root/'audit.json')
    assert audit['passed'] and audit['control_extraction_machine_function_metadata_descriptor_exact']
    objects = {role: Path(record['path']) for role, record in audit['objects'].items()}
    for role, record in audit['objects'].items():
        assert objects[role] == root/'inputs'/(role+'.o') and sha(objects[role]) == record['sha256']
    # Retain compiler-produced bitcode and textual IR; domain interpretation is
    # a separate inspection of these actual modules, never inferred from flags.
    ir = output/'IR'
    ir.mkdir()
    ir_records = []
    for index, path in enumerate(sorted((root/'inputs/bitcode').glob('*.bc'))):
        destination = ir/f'module-{index:03d}.ll'
        run(f'IR-{index:03d}', ['/opt/rocm/llvm/bin/llvm-dis', str(path), '-o', str(destination)], 90)
        ir_records.append(dict(bitcode=str(path.relative_to(root)), bitcode_sha256=sha(path),
            IR=str(destination.relative_to(root)), IR_sha256=sha(destination)))
    assert ir_records, 'Actual compiler IR missing'
    (output/'IR-records.json').write_text(json.dumps(ir_records, indent=2)+'\n')
    component = output/'component'
    run('component-configure', ['/usr/bin/cmake', '-S', str(root/'tools/qualification/q8_weight_cache_hint_component'),
        '-B', str(component), *common, '-DLIE_NATIVE_OBJECT='+str(objects['control']),
        '-DLIE_NATIVE_OBJECT_SHA256='+audit['objects']['control']['sha256'],
        '-DLIE_CANDIDATE_OBJECT='+str(objects['candidate']),
        '-DLIE_CANDIDATE_OBJECT_SHA256='+audit['objects']['candidate']['sha256'],
        '-DLIE_Q8_WEIGHT_CACHE_HINT_SYMBOL='+audit['roles']['candidate']['notes']['fields']['.name']])
    run('component-compile', ['/usr/bin/cmake', '--build', str(component), '--parallel', '2'])
    run('component-CTest', ['/usr/bin/ctest', '--test-dir', str(component), '--output-on-failure',
        '--output-junit', str(output/'component-tests.xml')], 600)
    tests(output/'component-tests.xml', COMPONENT_TESTS)
    component_commands = compiled(component/'compile_commands.json', 'component')
    binary = component/'lie-q8-weight-cache-hint-qualify'
    images = exact_linked_images(root, binary, audit, audit_root, output/'linked-images')
    run('build-info', [str(binary), '--build-info'], 60)
    info = read(output/'build-info.stdout')
    assert info['operator'] == 'q8-weight-cache-hint' and info['native_CU_mode'] and info['candidate_CU_mode']
    inputs(root)
    result = dict(passed=True, GPU_masked=True, GPU_used=False, model_inference=False,
        actual_numerical_HIP_units=0, reused_numerical_HIP_units=2, actual_fixture_HIP_units=2, actual_CTests=15,
        numerical_CTests=6, component_CTests=9, numerical_commands=numerical_commands,
        component_commands=component_commands, numerical_audit=audit, exact_linked_images=images,
        actual_compiler_IR_modules=len(ir_records), compiler_bitcode_reused_without_recompilation=True, weight_only_IR_domain_verified=False,
        binary=dict(path=str(binary.relative_to(root)), bytes=binary.stat().st_size,
                    sha256=sha(binary), build_info=info), journal=journal,
        numerical_GPU_qualified=False, performance_measured=False,
        normal_default_changed=False, future_grant=False)
    (output/'build-receipt.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in
                     ['numerical_commands', 'component_commands', 'numerical_audit', 'exact_linked_images', 'journal']}))


if __name__ == '__main__':
    build(Path(__file__).resolve().parent)
