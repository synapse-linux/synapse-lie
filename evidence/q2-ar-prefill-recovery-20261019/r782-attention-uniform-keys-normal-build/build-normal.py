# SPDX-License-Identifier: MIT
"""Compile one normal attention TU; preserve every other selected archive member."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

W = Path(__file__).resolve().parent
read = lambda path: json.loads(Path(path).read_bytes())
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert all(os.environ.get(key) == '-1' for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
c, parent = read(W / 'contract.json'), read(W / 'parent-build-receipt.json')
commands = []


def run(label, argv, cwd=W):
    argv = list(map(str, argv))
    with (W / (label + '.stdout')).open('xb') as out, (W / (label + '.stderr')).open('xb') as err:
        child = subprocess.run(argv, cwd=cwd, stdout=out, stderr=err, timeout=600)
    commands.append(dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=child.returncode))
    (W / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    if child.returncode:
        raise SystemExit(child.returncode)
    print(json.dumps(dict(label=label, actual_exit_code=0)), flush=True)


for pin in c['retained_link_inputs']:
    assert Path(pin['path']).stat().st_size == pin['bytes'] and sha(pin['path']) == pin['sha256']
vendor = W / 'vendor-selected'
executor = vendor / 'src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
assert sha(executor) == c['normal_executor_sha256']
run('canonical-provider-source', ['/usr/bin/cmake', '-DREPOSITORY=' + str(W),
    '-DQ8_NATIVE_SIGNATURE=ON', '-DLIE_HIP_ARCHITECTURE=gfx1151', '-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF',
    '-DOUTPUT_EXECUTOR=' + str(W / 'canonical-executor.cpp'),
    '-DOUTPUT_HEADER=' + str(W / 'canonical-executor.hpp'),
    '-P', W / 'tests/qwen_q8_k_cooperative_recipe.cmake'])
assert sha(W / 'canonical-executor.cpp') == sha(executor)
assert (W / 'canonical-executor.hpp').read_bytes() == (executor.parent / 'executor.hpp').read_bytes()
runtime = W / 'build/runtime'
run('configure-public-runtime', ['/usr/bin/cmake', '-G', 'Ninja', '-S', W / 'cmake/gufo-runtime',
    '-B', runtime, '-DGUFO_SOURCE=' + str(vendor), '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DLIE_HIP_ARCHITECTURE=gfx1151', '-DENGINE_ENABLE_HIP=ON',
    '-DLIE_QWEN_Q2_OPTIMIZED=ON', '-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF',
    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DCMAKE_BUILD_TYPE=RelWithDebInfo'])
db = read(runtime / 'compile_commands.json')
numeric, = [row for row in db if Path(row['file']).name == 'attention_uniform_keys_normal.hip']
args = shlex.split(numeric['command'])
assert {'-O3', '-ffast-math', '-fno-finite-math-only', '-std=c++20'}.issubset(args)
assert not any('UNIFORM_KEYS_MODEL_SCREEN' in arg for arg in args)
configured_executor, = [row for row in db if Path(row['file']).name == 'executor.cpp']
assert '-DLIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT=1' in shlex.split(configured_executor['command'])
bound = runtime / 'lie-attention-tagged/attention-qk-tagged-qualified.o'
run('build-public-attention-only', ['/usr/bin/cmake', '--build', runtime, '--parallel', '2',
    '--target', 'lie_attention_tagged_bound_object'])
assert bound.is_file()
sys.path.insert(0, str(W / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
import yaml

image, = extract_codeobjects(bound, W / 'normal-numerical-images')
notes = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--notes', image], text=True)
metadata = yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
by_name = {row['.name']: row for row in metadata}
assert set(by_name) == {row['symbol'] for row in c['qualified_functions'].values()}
function_proof = {}
elf, = json.loads(subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf',
    '--elf-output-style=JSON', '--symbols', '--sections', image], text=True))
assert elf['FileSummary']['Format'] == 'elf64-amdgpu'
image_bytes = image.read_bytes()
for phase, expected in c['qualified_functions'].items():
        symbol = expected['symbol']
        address, size, body = function_extent(image, symbol)
        assert size == expected['byte_size'] and hashlib.sha256(body).hexdigest() == expected['code_sha256']
        assert by_name[symbol] == expected['full_metadata']
        descriptor, = [row['Symbol'] for row in elf['Symbols'] if row['Symbol']['Name']['Name'] == symbol + '.kd']
        assert descriptor['Size'] == c['descriptor_layout']['descriptor_bytes'] == 64
        assert descriptor['Type']['Name'] == 'Object'
        section, = [row['Section'] for row in elf['Sections'] if row['Section']['Index'] == descriptor['Section']['Value']]
        assert section['Type']['Name'] == 'SHT_PROGBITS' and section['Flags']['Value'] & 2 and not section['Flags']['Value'] & 1
        offset = section['Offset'] + descriptor['Value'] - section['Address']
        assert section['Offset'] <= offset < offset + 64 <= section['Offset'] + section['Size'] <= len(image_bytes)
        raw = bytearray(image_bytes[offset:offset + 64])
        assert len(raw) == 64
        entry = c['descriptor_layout']['entry_offset']
        assert descriptor['Value'] + struct.unpack_from('<q', raw, entry)[0] == address
        raw[entry:entry + 8] = bytes(8)
        assert raw.hex() == c['qualified_descriptor_without_entry_hex'][phase]
        function_proof[phase] = dict(symbol=symbol, bytes=size, code_sha256=hashlib.sha256(body).hexdigest(),
            metadata=by_name[symbol], descriptor_resources_exact=True, entry_points_to_exact_function=True)
host_symbols = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '-sW', bound], text=True)
numeric_object = runtime / args[args.index('-o') + 1]
original_symbols = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '-sW', numeric_object], text=True)
alias_proof = {}
for phase in ('early', 'late'):
    alias = 'lie_attn_qk_tagged_' + phase + '_handle'
    rows = [line.split() for line in host_symbols.splitlines() if line.split() and line.split()[-1] == alias]
    assert len(rows) == 1 and rows[0][2] == '8' and rows[0][3] == 'OBJECT' and rows[0][6] != 'UND'
    source, = [line.split() for line in original_symbols.splitlines() if line.split() and line.split()[-1] == c['qualified_functions'][phase]['symbol']]
    assert rows[0][1:7] == source[1:7]
    alias_proof[phase] = dict(alias=alias, original_symbol=source[-1], fields=source[1:7], compiler_handle_object_identity_verified=True)
assert alias_proof['early']['fields'] != alias_proof['late']['fields']

contract = W / 'build/contracts'
run('configure-host-contracts', ['/usr/bin/cmake', '-G', 'Ninja', '-S', W / 'tools/qualification/attention_tagged_model',
    '-B', contract, '-DCMAKE_BUILD_TYPE=Release'])
run('build-host-contracts', ['/usr/bin/cmake', '--build', contract, '--parallel', '2'])
run('CTest-host-contracts', ['/usr/bin/ctest', '--test-dir', contract, '--output-on-failure',
    '--output-junit', W / 'host-contracts.xml'])
key = W / 'build/linked-key'
run('configure-linked-key', ['/usr/bin/cmake', '-G', 'Ninja', '-S', W / 'normal-key-contract',
    '-B', key, '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DLIE_BOUND_OBJECT=' + str(bound), '-DLIE_BOUND_SHA256=' + sha(bound)])
run('build-linked-key', ['/usr/bin/cmake', '--build', key, '--parallel', '2'])
run('CTest-linked-key', ['/usr/bin/ctest', '--test-dir', key, '--output-on-failure',
    '--output-junit', W / 'linked-key.xml'])
tests = [row for name in ('host-contracts.xml', 'linked-key.xml') for row in ET.parse(W / name).getroot().findall('testcase')]
expected_tests = {f'attention_tagged_{kind}_{mode}' for kind in ('model', 'automatic', 'compatibility', 'uniform_entry') for mode in ('normal', 'sanitized')}
expected_tests |= {f'tagged_residency_{kind}_{mode}' for kind in ('normal', 'null_early', 'null_late') for mode in ('normal', 'sanitized')}
expected_tests |= {'attention_tagged_source_recipe', 'attention_tagged_automatic_policy', 'normal_key_normal', 'normal_key_sanitized'}
assert len(tests) == 18 and {row.get('name') for row in tests} == expected_tests
assert all(row.get('status', 'run') == 'run' and not any(row.find(tag) is not None for tag in ('failure', 'error', 'skipped')) for row in tests)

B = W / 'build/model'
B.mkdir(parents=True)
original = Path(c['parent_archive_path'])
archive = B / original.name
shutil.copyfile(original, archive)
run('bind-normal-attention-member', ['/usr/bin/ar', 'r', archive, bound])
before = subprocess.check_output(['/usr/bin/ar', 't', original], text=True).splitlines()
after = subprocess.check_output(['/usr/bin/ar', 't', archive], text=True).splitlines()
assert before.count(bound.name) == 1 and after == before
for name in before:
    if name != bound.name:
        assert subprocess.check_output(['/usr/bin/ar', 'p', original, name]) == subprocess.check_output(['/usr/bin/ar', 'p', archive, name]), name
expected_images = Counter(c['parent_image_sha256'])
assert expected_images[c['replaced_parent_image_sha256']] == 1
expected_images.subtract([c['replaced_parent_image_sha256']])
expected_images += Counter([sha(image)])
assert sum(expected_images.values()) == 39
binaries, links, fatbins = {}, {}, {}
for role, recipe in parent['link_commands'].items():
    argv = list(recipe['argv'])
    output = argv.index('-o') + 1
    for index, item in enumerate(argv):
        if item == str(original):
            argv[index] = str(archive)
        elif index == output or item.startswith(('-Wl,-Map=', '-Wl,--dependency-file=')):
            argv[index] = item.replace(str(original.parent), str(B))
    assert str(archive) in argv and str(original) not in argv
    run('link-normal-' + role, argv, recipe['cwd'])
    binary = Path(argv[output])
    actual = extract_codeobjects(binary, W / ('normal-images-' + role))
    assert Counter(sha(path) for path in actual) == expected_images
    assert b'LIE_DIAG_ATTENTION_UNIFORM_KEYS\0' not in binary.read_bytes()
    raw = B / (role + '-fatbin.bin')
    run('fatbin-' + role, ['/usr/bin/objcopy', '-O', 'binary', '--only-section=.hip_fatbin', binary, raw])
    fatbins[role] = sha(raw)
    run('masked-' + role, [binary, '--help'] if role == 'server' else [binary, '--suite', 'core', '--build-info'])
    binaries[role] = dict(path=str(binary.relative_to(W)), sha256=sha(binary), bytes=binary.stat().st_size)
    links[role] = dict(argv=argv, cwd=recipe['cwd'])
assert len(set(fatbins.values())) == 1
for pin in c['retained_link_inputs']:
    assert sha(pin['path']) == pin['sha256'], pin['path']
receipt = dict(passed=True, GPU_used=False, model_inference=False, actual_CTests=18,
    numerical_TUs_compiled=1, executor_recompiled=False, C17_owner_recompiled=False,
    only_replaced_archive_member=bound.name, all_other_model_members_exact=True,
    all38_unrelated_images_exact=True, complete_image_count=39,
    qualified_function_proof=function_proof, normal_image_sha256=sha(image),
    actual_public_compile_command=numeric, canonical_executor_sha256=sha(executor),
    host_handle_objects_and_actual_linked_key_tested=True, alias_proof=alias_proof, binaries=binaries, link_commands=links,
    archives=dict(model=dict(path=str(archive.relative_to(W)), sha256=sha(archive))),
    shared_fatbin_sha256=next(iter(fatbins.values())), commands=commands,
    normal_artifact_promoted=False, actual_normal_model_GPU_execution=False,
    model_performance_measured=False, future_grant=False)
(W / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=18, binaries=binaries, GPU_used=False)))
