# SPDX-License-Identifier: MIT
"""Masked private HC coefficient compile, ten CTests and complete native/ABI audit."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

W = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())
assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
c = read(W / 'input-contract.json')
for name, digest in c['input_sha256'].items(): assert sha(W / name) == digest, name
commands = []


def run(name, argv):
    with (W / (name + '.stdout')).open('xb') as out, (W / (name + '.stderr')).open('xb') as err:
        x = subprocess.run(argv, cwd=W, stdout=out, stderr=err, timeout=600)
    commands.append(dict(name=name, argv=argv, actual_exit_code=x.returncode))
    (W / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    if x.returncode: raise SystemExit(x.returncode)


B = W / 'numerical-build'
record = W / c['reference_record']['path']
run('configure', ['/usr/bin/cmake', '-S', str(W / 'tools/qualification/hc_next_weights'), '-B', str(B),
    '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DLIE_HNW_BUILD_HIP=ON',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DPython3_EXECUTABLE=/usr/bin/python3', '-DLIE_HNW_NATIVE_RECORD=' + str(record),
    '-DLIE_HNW_NATIVE_RECORD_SHA256=' + sha(record)])
run('build', ['/usr/bin/cmake', '--build', str(B), '--parallel', '2'])
run('CTest', ['/usr/bin/ctest', '--test-dir', str(B), '--output-on-failure',
    '--output-junit', str(W / 'CTest.xml')])
tests = ET.parse(W / 'CTest.xml').getroot().findall('testcase')
names = {'hc-next-weights-' + kind + '-' + mode for kind in ('address', 'binding', 'entry', 'graph')
    for mode in ('normal', 'sanitized')} | {'hc-next-weights-source-composition', 'hc-next-weights-audit-controls'}
assert len(tests) == 10 and {t.attrib['name'] for t in tests} == names
assert all(t.get('status', 'run') == 'run' and not any(t.find(k) is not None for k in
    ('failure', 'error', 'skipped')) for t in tests)
compiled = read(B / 'compile_commands.json')
hip = [x for x in compiled if x['file'].endswith('.hip')]
assert len(hip) == 1 and Path(hip[0]['file']).name == 'hc-next-weights-probe.hip'
flags = shlex.split(hip[0]['command']) if 'command' in hip[0] else hip[0]['arguments']
assert {'-O3', '-ffast-math', '-fno-finite-math-only'}.issubset(flags)
assert '-mcumode' not in flags
objects = list(B.rglob('hc-next-weights-probe.hip.o'))
assert len(objects) == 1
shutil.copyfile(objects[0], W / 'candidate.o')
sys.path.insert(0, str(W / 'tools/qualification'))
spec = importlib.util.spec_from_file_location('hc_weights_build_audit', W / 'tools/qualification/hc-next-weights-audit.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
audit = m.audit(W / 'candidate.o', W / c['reference_image']['path'],
    c['reference_image']['sha256'], c['native_function_sha256'], W / 'numerical-images',
    '/opt/rocm/llvm/bin/llvm-readelf', '/opt/rocm/llvm/bin/llvm-objdump')
shutil.copyfile(audit['image']['path'], W / 'expected-hc-pair.hsaco')
out = dict(passed=True, GPU_used=False, GPU_masked=True, model_inference=False,
    actual_CTests=10, skipped_CTests=0, numerical_translation_units_compiled=1,
    native_control_copy_recompiled=True, native_control_function_metadata_descriptor_exact=True,
    native_normal_archive_modified=False, commands=commands, contract=c, static_audit=audit,
    object=dict(path='candidate.o', bytes=(W / 'candidate.o').stat().st_size, sha256=sha(W / 'candidate.o')),
    actual_GPU_numerics=False, operator_performance_assessed=False, normal_default_changed=False,
    future_grant=False)
(W / 'build-receipt.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=10, GPU_used=False, native_control_exact=True)))
