# SPDX-License-Identifier: MIT
"""Link the full HC fixture against the unchanged audited R766 numerical object."""
import hashlib, importlib.util, json, os
from pathlib import Path
import shlex, subprocess, sys

W = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())
assert all(os.environ.get(k) == '-1' for k in
    ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
c = read(W / 'input-contract.json')
for name, want in c['input_sha256'].items(): assert sha(W / name) == want, name
old = read(W / 'retained/build-receipt.json')
assert old['passed'] and old['actual_CTests'] == 10 and old['skipped_CTests'] == 0
obj = W / 'retained/candidate.o'
assert sha(obj) == old['object']['sha256']
commands = []


def run(name, argv, mask=True):
    with (W / (name + '.stdout')).open('xb') as out, (W / (name + '.stderr')).open('xb') as err:
        x = subprocess.run(argv, cwd=W, stdout=out, stderr=err, timeout=600)
    commands.append(dict(name=name, argv=argv, actual_exit_code=x.returncode))
    (W / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    if x.returncode: raise SystemExit(x.returncode)


B = W / 'client-build'
run('configure', ['/usr/bin/cmake', '-S', str(W / 'tools/qualification/hc_next_weights_gpu'),
    '-B', str(B), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DLIE_HC_OBJECT=' + str(obj), '-DLIE_HC_OBJECT_SHA256=' + sha(obj)])
run('build', ['/usr/bin/cmake', '--build', str(B), '--parallel', '2'])
binary = B / 'lie-hc-next-weights-qualify'
run('build-info', [str(binary), '--build-info'])
info = json.loads((W / 'build-info.stdout').read_bytes())
assert info == dict(synthetic=True, model_inference=False, target='gfx1151',
    operator='hc-next-weights', gate_stride=513, performance_assessed=False)
compiled = read(B / 'compile_commands.json')
assert {Path(x['file']).name for x in compiled} == {'hc-next-weights-gpu.cpp', 'capture-loaded-main.cpp'}
assert all(not x['file'].endswith('.hip') for x in compiled)
sys.path.insert(0, str(W / 'tools/qualification'))
spec = importlib.util.spec_from_file_location('linked_hc_weights_audit', W / 'tools/qualification/hc-next-weights-audit.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
a = m.audit(binary, W / 'retained/native.hsaco', sha(W / 'retained/native.hsaco'),
    c['native_function_sha256'], W / 'linked-images',
    '/opt/rocm/llvm/bin/llvm-readelf', '/opt/rocm/llvm/bin/llvm-objdump')
assert a['image']['sha256'] == old['static_audit']['image']['sha256'] == sha(W / 'retained/expected-hc-pair.hsaco')
assert sha(obj) == old['object']['sha256']
out = dict(passed=True, GPU_used=False, GPU_masked=True, model_inference=False,
    numerical_translation_units_compiled=0, inherited_actual_CTests=10, new_CTests_executed=0,
    original_numerical_object_unchanged=True, complete_linked_pair_image_exact=True,
    native_control_function_metadata_descriptor_exact=True, commands=commands,
    binary=dict(path=str(binary.relative_to(W)), sha256=sha(binary), bytes=binary.stat().st_size, build_info=info),
    source_contract=c, numerical_build_receipt_sha256=sha(W / 'retained/build-receipt.json'),
    static_audit=a, actual_GPU_numerics=False, operator_performance_assessed=False,
    normal_default_changed=False, future_grant=False)
(W / 'build-receipt.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, numerical_recompile=False, linked_image_exact=True)))
