# SPDX-License-Identifier: MIT
"""Build the three metadata-only view fixes; reuse every numerical object."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

W = Path(__file__).resolve().parent
read = lambda path: json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert all(os.environ.get(key) == '-1' for key in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
c, parent = read(W / 'contract.json'), read(W / 'parent-build-receipt.json')
commands = []


def run(label, argv, cwd=W):
    argv = list(map(str, argv))
    with (W / (label + '.stdout')).open('xb') as out, (W / (label + '.stderr')).open('xb') as err:
        result = subprocess.run(argv, cwd=cwd, stdout=out, stderr=err, timeout=600)
    commands.append(dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=result.returncode))
    (W / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert result.returncode == 0, label
    print(json.dumps(dict(label=label, actual_exit_code=0)), flush=True)


for pin in c['retained_link_inputs']:
    assert Path(pin['path']).stat().st_size == pin['bytes'] and sha(pin['path']) == pin['sha256']
assert sha(W / 'parent-build-receipt.json') == c['parent_build_receipt_sha256']
vendor = W / 'vendor-selected'
executor = vendor / 'src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
assert sha(executor) == c['expected_executor_sha256']
run('canonical-provider-source', ['/usr/bin/cmake', '-DREPOSITORY=' + str(W),
    '-DQ8_NATIVE_SIGNATURE=ON', '-DLIE_HIP_ARCHITECTURE=gfx1151', '-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF',
    '-DOUTPUT_EXECUTOR=' + str(W / 'canonical-executor.cpp'),
    '-DOUTPUT_HEADER=' + str(W / 'canonical-executor.hpp'),
    '-P', W / 'tests/qwen_q8_k_cooperative_recipe.cmake'])
assert sha(W / 'canonical-executor.cpp') == c['expected_executor_sha256']
assert (W / 'canonical-executor.hpp').read_bytes() == (executor.parent / 'executor.hpp').read_bytes()
source = executor.read_text()
assert source.count('lie_gufo::unbound_matrix_view(') == 3
assert 'auto kv = l.attn_qkv;' not in source
assert (source.replace('auto kv = lie_gufo::unbound_matrix_view(l.attn_qkv);',
                       'auto kv = l.attn_qkv;')
    .replace('DeviceTensor view = lie_gufo::unbound_matrix_view(model_->output());',
             'DeviceTensor view = model_->output();')
    .replace('  view.rows = LIE_QWEN_MTP_DRAFT_PREFIX;\n',
             '  view.rows = LIE_QWEN_MTP_DRAFT_PREFIX;\n  view.lie_matrix_plan[0] = view.lie_matrix_plan[1] = UINT16_MAX;\n')
    .replace('  view.rows = LIE_QWEN_MTP_DRAFT_TABLE;\n',
             '  view.rows = LIE_QWEN_MTP_DRAFT_TABLE;\n  view.lie_matrix_plan[0] = view.lie_matrix_plan[1] = UINT16_MAX;\n')) == Path(c['original_executor_path']).read_text()
contracts = W / 'build/contracts'
run('configure-host-contracts', ['/usr/bin/cmake', '-G', 'Ninja', '-S', W / 'host-contracts',
                               '-B', contracts, '-DCMAKE_BUILD_TYPE=Release'])
run('build-host-contracts', ['/usr/bin/cmake', '--build', contracts, '--parallel', '2'])
run('CTest-host-contracts', ['/usr/bin/ctest', '--test-dir', contracts, '--output-on-failure',
                           '--output-junit', W / 'host-contracts.xml'])
tests = ET.parse(W / 'host-contracts.xml').getroot().findall('testcase')
assert len(tests) == 4
assert {row.get('name') for row in tests} == {f'matrix_{kind}_{mode}'
    for kind in ('scope', 'routes') for mode in ('normal', 'sanitized')}
assert all(not any(row.find(tag) is not None for tag in ('failure', 'error', 'skipped')) for row in tests)
B = W / 'build/model'
B.mkdir(parents=True)
recipe = parent['normal_executor_compile_command']
argv = [arg.replace(c['parent_workspace'], str(W)) for arg in recipe['argv']]
for i, arg in enumerate(argv):
    # Earlier qualified capsules supplied the same headers through a retained
    # provider-source alias. Read the staged, hash-bound copies instead.
    if '/provider-source' in arg:
        suffix = arg.split('/provider-source', 1)[1]
        argv[i] = ('-I' if arg.startswith('-I') else '') + str(vendor) + suffix
    elif arg.startswith('-I') and arg.endswith('/workspace/tools'):
        argv[i] = '-I' + str(W / 'tools')
argv[argv.index('-o') + 1] = str(B / 'executor.cpp.o')
argv[argv.index('-c') + 1] = str(executor)
assert argv[0] == '/usr/bin/c++' and '-std=c++20' in argv
run('compile-host-executor', argv)
original = Path(c['parent_archive_path'])
archive = B / original.name
shutil.copyfile(original, archive)
run('replace-host-executor-only', ['/usr/bin/ar', 'r', archive, B / 'executor.cpp.o'])
before = subprocess.check_output(['/usr/bin/ar', 't', original], text=True).splitlines()
assert before.count('executor.cpp.o') == 1
assert subprocess.check_output(['/usr/bin/ar', 't', archive], text=True).splitlines() == before
for name in before:
    expected = (B / name).read_bytes() if name == 'executor.cpp.o' else subprocess.check_output(['/usr/bin/ar', 'p', original, name])
    assert subprocess.check_output(['/usr/bin/ar', 'p', archive, name]) == expected, name
sys.path.insert(0, str(W / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
binaries, links = {}, {}
for role, recipe in parent['link_commands'].items():
    argv = list(recipe['argv'])
    index = argv.index('-o') + 1
    for i, item in enumerate(argv):
        if item == str(original):
            argv[i] = str(archive)
        elif i == index or item.startswith(('-Wl,-Map=', '-Wl,--dependency-file=')):
            argv[i] = item.replace(str(original.parent), str(B))
    assert str(archive) in argv and str(original) not in argv
    run('link-' + role, argv, recipe['cwd'])
    binary = Path(argv[index])
    images = extract_codeobjects(binary, W / ('images-' + role))
    assert Counter(sha(path) for path in images) == Counter(c['expected_image_sha256'])
    fatbin = B / (role + '-fatbin.bin')
    run('extract-fatbin-' + role, ['/usr/bin/objcopy', '-O', 'binary', '--only-section=.hip_fatbin', binary, fatbin])
    assert sha(fatbin) == parent['shared_fatbin_sha256']
    run('masked-' + role, [binary, '--help'] if role == 'server' else [binary, '--suite', 'core', '--build-info'])
    binaries[role] = dict(path=str(binary.relative_to(W)), sha256=sha(binary), bytes=binary.stat().st_size)
    links[role] = dict(argv=argv, cwd=recipe['cwd'])
for pin in c['retained_link_inputs']:
    assert sha(pin['path']) == pin['sha256']
receipt = dict(passed=True, actual_CTests=4, commands=commands, binaries=binaries,
    link_commands=links, normal_executor_compile_command=dict(argv=commands[-1]['argv'], cwd=str(W)),
    archive=dict(path=str(archive.relative_to(W)), sha256=sha(archive)),
    canonical_executor_sha256=sha(executor), unchanged_other_archive_members=True,
    only_recompiled_model_member='executor.cpp.o', numerical_TUs_compiled=0,
    all39_GPU_images_exact=True, shared_fatbin_sha256=parent['shared_fatbin_sha256'],
    actual_public_source_composition_verified=True, strict_parent_catalog_validation_preserved=True,
    GPU_used=False, model_inference=False, normal_artifact_promoted=False, future_grant=False)
# Preserve the actual executor command rather than the final masked preflight.
receipt['normal_executor_compile_command'] = next(row for row in commands if row['label'] == 'compile-host-executor')
(W / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=4, numerical_TUs_compiled=0, all39_GPU_images_exact=True, binaries=binaries)))
