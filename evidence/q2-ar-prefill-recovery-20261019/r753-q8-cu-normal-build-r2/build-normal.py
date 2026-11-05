# SPDX-License-Identifier: MIT
"""Build public CU objects and one shared normal provider over exact native inputs."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

W = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
c = read(W / 'contract.json')
parent = read(W / 'parent-build-receipt.json')
for row in c['retained_link_inputs']:
    assert sha(row['path']) == row['sha256'], row['path']
commands = []


def run(label, argv, cwd=W):
    argv = list(map(str, argv))
    with (W / (label + '.stdout')).open('xb') as out, (W / (label + '.stderr')).open('xb') as err:
        child = subprocess.run(argv, cwd=cwd, stdout=out, stderr=err, timeout=600)
    commands.append(dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=child.returncode))
    (W / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    if child.returncode: raise SystemExit(child.returncode)
    print(json.dumps(dict(label=label, actual_exit_code=child.returncode)), flush=True)


runtime = W / 'build/runtime'
B = W / 'build/model'
B.mkdir(parents=True)
vendor = W / 'vendor-selected'
executor = vendor / 'src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
assert sha(executor) == c['normal_executor_sha256']
run('canonical-provider-source', ['/usr/bin/cmake', '-DREPOSITORY=' + str(W),
    '-DQ8_NATIVE_SIGNATURE=ON', '-DLIE_HIP_ARCHITECTURE=gfx1151',
    '-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF', '-DOUTPUT_EXECUTOR=' + str(W / 'canonical-executor.cpp'),
    '-DOUTPUT_HEADER=' + str(W / 'canonical-executor.hpp'),
    '-P', W / 'tests/qwen_q8_k_cooperative_recipe.cmake'])
assert sha(W / 'canonical-executor.cpp') == sha(executor)
assert (W / 'canonical-executor.hpp').read_bytes() == (
    vendor / 'src/models/qwen38_flash_next/kernels/rocm/executor.hpp').read_bytes()
run('configure-public-runtime', ['/usr/bin/cmake', '-G', 'Ninja', '-S', W / 'cmake/gufo-runtime',
    '-B', runtime, '-DGUFO_SOURCE=' + str(vendor), '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DLIE_HIP_ARCHITECTURE=gfx1151', '-DENGINE_ENABLE_HIP=ON',
    '-DLIE_QWEN_Q2_OPTIMIZED=ON', '-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF',
    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DCMAKE_BUILD_TYPE=RelWithDebInfo'])
db = read(runtime / 'compile_commands.json')
selected = {}
for role, name in [('numeric', 'q8-cu-mode-probe.hip'), ('submit', 'qwen_q8_cu_submit.c'),
                   ('residency', 'q8_cu_residency.hip'), ('observer', 'qwen_kernel_plan.c')]:
    row, = [r for r in db if Path(r['file']).name == name]
    argv = shlex.split(row['command'])
    if role == 'numeric':
        assert {'-mcumode', '-O3', '-ffast-math', '-fno-finite-math-only'}.issubset(argv)
    if role == 'residency': assert '--offload-host-only' in argv
    if role in ('submit', 'observer'): assert '-std=c17' in argv
    selected[role] = dict(row, output=argv[argv.index('-o') + 1])
normal_executor, = [r for r in db if Path(r['file']).name == 'executor.cpp']
assert '-DLIE_QWEN_Q8_CU_MODE_ENABLED=1' in shlex.split(normal_executor['command'])
bound = runtime / 'lie-q8-cu-mode/q8-cu-mode-bound.o'
run('build-public-objects', ['/usr/bin/cmake', '--build', runtime, '--parallel', '2', '--target',
    'lie_qwen_q8_cu_bound', *[r['output'] for k, r in selected.items() if k != 'numeric']])
objects = {k: runtime / r['output'] for k, r in selected.items()}
assert all(p.is_file() for p in [bound, *objects.values()])
for role in ('submit', 'residency', 'observer'):
    assert '.hip_fatbin' not in subprocess.check_output(
        ['/opt/rocm/llvm/bin/llvm-readelf', '-SW', str(objects[role])], text=True)
sys.path.insert(0, str(W / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
import yaml
images = extract_codeobjects(bound, W / 'normal-numerical-images')
assert len(images) == 1
image = images[0]
notes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(image)], text=True)
metadata = yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
assert len(metadata) == 1 and metadata[0] == c['qualified_CU_metadata']
_, size, body = function_extent(image, c['candidate_symbol'])
assert size == c['qualified_CU_function_bytes'] and hashlib.sha256(body).hexdigest() == c['qualified_CU_function_sha256']
qualifier = W / 'build/contracts'
run('configure-contracts', ['/usr/bin/cmake', '-G', 'Ninja', '-S', W / 'tools/qualification/q8_cu_normal',
    '-B', qualifier, '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++', '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm',
    '-DLIE_Q8_CU_BOUND=' + str(bound), '-DLIE_Q8_CU_BOUND_SHA256=' + sha(bound),
    '-DLIE_Q8_CU_RESIDENCY=' + str(objects['residency']),
    '-DLIE_Q8_CU_RESIDENCY_SHA256=' + sha(objects['residency'])])
run('build-contracts', ['/usr/bin/cmake', '--build', qualifier, '--parallel', '2'])
run('CTest', ['/usr/bin/ctest', '--test-dir', qualifier, '--output-on-failure',
    '--output-junit', W / 'CTest.xml'])
tests = ET.parse(W / 'CTest.xml').getroot().findall('testcase')
assert len(tests) == 24 and all(t.get('status', 'run') == 'run' and not any(
    t.find(tag) is not None for tag in ('failure', 'error', 'skipped')) for t in tests)

# Retain the accepted non-CU executor flags and change only source/include/output
# coordinates plus the normal public target's new CU selection definition.
prior = next(row for row in parent['commands'] if row['label'] == 'compile-automatic-shared-executor')
argv = [a.replace(c['parent_workspace'] + '/build/attention-tagged-normal-r718/source', str(vendor)).replace(
    c['parent_workspace'] + '/include', str(W / 'include')).replace(
    c['parent_workspace'] + '/adapters', str(W / 'adapters')).replace(
    c['parent_workspace'] + '/kernels', str(W / 'kernels')) for a in prior['argv']]
argv[argv.index('-c') + 1] = str(executor)
argv[argv.index('-o') + 1] = str(B / 'executor.cpp.o')
argv[1:1] = ['-DLIE_QWEN_Q8_CU_MODE_ENABLED=1']
assert '-DLIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT=1' in argv
assert not any(a.startswith(c['parent_workspace'] + '/include') for a in argv)
run('compile-normal-shared-executor', argv)
executor_recipe = dict(argv=list(argv), cwd=str(W))
archives = {}
for role, pin in parent['archives'].items():
    old = Path(c['parent_workspace']) / pin['path']
    assert sha(old) == pin['sha256']
    archive = B / old.name
    shutil.copyfile(old, archive)
    before = subprocess.check_output(['/usr/bin/ar', 't', old], text=True).splitlines()
    additions = []
    if 'qwen_kernel_plan.c.o' in before: additions.append(objects['observer'])
    if role == 'model': additions += [B / 'executor.cpp.o', bound, objects['submit'], objects['residency']]
    if additions: run('bind-normal-' + role, ['/usr/bin/ar', 'r', archive, *additions])
    after = subprocess.check_output(['/usr/bin/ar', 't', archive], text=True).splitlines()
    assert len(after) == len(set(after))
    changed = {p.name for p in additions}
    assert after == before + [p.name for p in additions if p.name not in before]
    for name in before:
        if name not in changed:
            assert subprocess.check_output(['/usr/bin/ar', 'p', old, name]) == subprocess.check_output(
                ['/usr/bin/ar', 'p', archive, name]), (role, name)
    archives[role] = dict(path=str(archive.relative_to(W)), sha256=sha(archive),
        changed_or_added_members=sorted(changed), other_members_exact=True)
replacements = {str(Path(c['parent_workspace']) / p['path']): str(W / archives[role]['path'])
    for role, p in parent['archives'].items()}
binaries, links, fatbins = {}, {}, {}
for role, recipe in parent['link_commands'].items():
    argv = [replacements.get(a, a) for a in recipe['argv']]
    original = c['parent_workspace'] + '/build/attention-tagged-normal-r718'
    for i, item in enumerate(argv):
        if i == argv.index('-o') + 1 or item.startswith(('-Wl,-Map=', '-Wl,--dependency-file=')):
            argv[i] = item.replace(original, str(B))
    assert not any('--wrap=lie_hip_qwen_q8_vector_k_cooperative' in a for a in argv)
    run('link-normal-' + role, argv, recipe['cwd'])
    binary = Path(argv[argv.index('-o') + 1])
    assert b'LIE_DIAG_Q8_CU_MODE\0' not in binary.read_bytes()
    loaded = extract_codeobjects(binary, W / ('normal-images-' + role))
    assert Counter(sha(p) for p in loaded) == Counter(c['parent_image_sha256']) + Counter([sha(image)])
    raw = B / (role + '-fatbin.bin')
    run('fatbin-' + role, ['/usr/bin/objcopy', '-O', 'binary', '--only-section=.hip_fatbin', binary, raw])
    fatbins[role] = sha(raw)
    run('masked-' + role, [binary, '--help'] if role == 'server' else [binary, '--suite', 'core', '--build-info'])
    binaries[role] = dict(path=str(binary.relative_to(W)), sha256=sha(binary))
    links[role] = dict(argv=argv, cwd=recipe['cwd'])
assert len(set(fatbins.values())) == 1
for row in c['retained_link_inputs']: assert sha(row['path']) == row['sha256']
receipt = dict(passed=True, GPU_used=False, model_inference=False, actual_CTests=24,
    numerical_TUs_compiled=1, native_numerical_objects_recompiled=False,
    actual_canonical_provider_source_verified=True, explicit_shared_C17_call=True,
    automatic_normal_CU_target=True, runtime_environment_selector=False,
    all38_original_images_exact=True, qualified_CU_function_and_metadata_exact=True,
    normal_CU_image_sha256=sha(image), normal_CU_image_bytes=image.stat().st_size,
    qualified_CU_function_sha256=hashlib.sha256(body).hexdigest(),
    parent_image_sha256=c['parent_image_sha256'], normal_CU_metadata=metadata[0],
    actual_public_compile_commands=selected, normal_executor_compile_command=executor_recipe,
    archives=archives, binaries=binaries, link_commands=links, commands=commands,
    shared_fatbin_sha256=next(iter(fatbins.values())),
    source_sha256=c['source_sha256'], normal_artifact_promoted=False,
    actual_normal_model_GPU_test=False, new_normal_PP_TG=False, future_grant=False)
(W / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=24, binaries=binaries, GPU_used=False)))
