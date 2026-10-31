# SPDX-License-Identifier: MIT
"""Correct the host lookup key; retain numerical objects and the failed build."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import shlex
import subprocess
from elftools.elf.elffile import ELFFile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
P = E / 'r698-ssm-group8-model-preparation'
B = R / 'build/ssm-group8-model-r700'
read = lambda p: json.loads(p.read_text())
def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

assert all(os.environ.get(k) == '-1' for k in ['ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
old = read(P / 'build-receipt.json')
failure = read(E / 'r699-ssm-group8-model8k/failure-audit.json')
assert failure['audit_passed'] and not failure['workload_passed'] and failure['retirement_verified']
changed = {'include/lie/hip_qwen_ssm_group8_model.h', 'kernels/hip/qwen_flash/ssm_group8_residency.hip',
           'tests/test_qwen_ssm_group8_residency.cpp'}
for name, want in old['source_sha256'].items():
    if name not in changed:
        assert sha(R / name) == want, name
for pin in [*old['archives'].values(), *old['binaries'].values(), old['qualified_object']]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
assert not B.exists()
B.mkdir()
(B / 'tmp').mkdir()
os.environ['TMPDIR'] = str(B / 'tmp')
commands = []
def run(label, argv, expected=0, cwd=R):
    argv = list(map(str, argv))
    with (H / (label + '.log')).open('xb') as out:
        code = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, timeout=300).returncode
    commands.append(dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=code, expected_exit_code=expected))
    (H / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    print(json.dumps(dict(completed=label, actual_exit_code=code)), flush=True)
    if code != expected:
        print((H / (label + '.log')).read_text()[-4000:], flush=True)
        raise SystemExit(code or 1)

contract = R / 'build/ssm-group8-model-contract-r700'
run('configure-contract', ['cmake', '-G', 'Ninja', '-S', R / 'tools/qualification/ssm_group8_model', '-B', contract, '-DCMAKE_BUILD_TYPE=Debug'])
run('build-contract', ['cmake', '--build', contract, '-j', '2'])
run('test-contract', ['ctest', '--test-dir', contract, '--output-on-failure', '-j', '1'])

# Resolve the compiler-generated getter from a previously qualified object.
# Its table returns the data-handle address; that handle stores the launch stub.
prior = read(E / 'r682-output-fixed-preparation/ISA-audit.json')['object']
assert sha(R / prior['path']) == prior['sha256']
with (R / prior['path']).open('rb') as source:
    elf = ELFFile(source)
    syms = elf.get_section_by_name('.symtab')
    getter, = [s for s in syms.iter_symbols() if s.name == 'lie_qualify_output_fixed_kernel']
    code = elf.get_section(getter['st_shndx']).data()[getter['st_value']:getter['st_value'] + getter['st_size']]
    assert code.hex() == '83ff02771189f8488d0d00000000486304814801c8c331c0c3'
    handle, = [s for s in syms.iter_symbols() if 'OutputFullTileKernel' in s.name and s['st_info']['type'] == 'STT_OBJECT']
    rel, = [x for x in elf.get_section_by_name('.rela.rodata').iter_relocations() if x['r_offset'] == 32]
    section = syms.get_symbol(rel['r_info_sym'])
    assert rel['r_info_type'] == 2 and section['st_shndx'] == handle['st_shndx']
    # lea table_base=24; table entry at32 contains S+A-P. add base yields32.
    assert 24 + section['st_value'] + rel['r_addend'] - rel['r_offset'] == handle['st_value'] == 32
key_proof = dict(passed=True, GPU_used=False, getter_object=prior,
    getter='lie_qualify_output_fixed_kernel', compiler_getter_returns='data handle address',
    stored_handle_value='distinct relocated launch stub', no_numeric_rebuild=True)
(H / 'compiler-key-proof.json').write_text(json.dumps(key_proof, indent=2) + '\n')

row = old['actual_public_compile_commands']['residency']
recipe = shlex.split(row['command'])
resident = B / 'ssm_group8_residency.hip.o'
argv = list(recipe)
argv[argv.index('-o') + 1] = str(resident)
run('compile-host-residency', argv, cwd=row['directory'])
with resident.open('rb') as source:
    section = ELFFile(source).get_section_by_name('.hip_fatbin')
    assert section is None or not section.data_size

archives = {}
for role, pin in old['archives'].items():
    original = R / pin['path']
    archive = B / original.name
    run('copy-' + role, ['cp', '--reflink=auto', original, archive])
    if role == 'model':
        run('replace-residency', ['ar', 'r', archive, resident])
        names = subprocess.check_output(['ar', 't', original], text=True).splitlines()
        assert subprocess.check_output(['ar', 't', archive], text=True).splitlines() == names
        for name in names:
            if name != resident.name:
                assert subprocess.check_output(['ar', 'p', original, name]) == subprocess.check_output(['ar', 'p', archive, name]), name
    else:
        assert sha(archive) == pin['sha256']
    archives[role] = dict(pin, path=str(archive.relative_to(R)), sha256=sha(archive))

old_build = R / 'build/ssm-group8-model-r698'
binaries, links, fatbins = {}, {}, {}
for role, link in old['link_commands'].items():
    argv = [x.replace(str(old_build), str(B)) for x in link['argv']]
    run('link-' + role, argv, cwd=link['cwd'])
    binary = Path(argv[argv.index('-o') + 1])
    run('masked-' + role, [binary, '--help'] if role == 'server' else [binary, '--suite', 'core', '--build-info'])
    with binary.open('rb') as source:
        fatbins[role] = hashlib.sha256(ELFFile(source).get_section_by_name('.hip_fatbin').data()).hexdigest()
    assert fatbins[role] == old['shared_fatbin_sha256']
    binaries[role] = dict(path=str(binary.relative_to(R)), sha256=sha(binary))
    links[role] = dict(argv=argv, cwd=link['cwd'])

# Test the real compiled bridge linked against the real saved handle, rather
# than only a source-inclusion mock. The actual old object must be rejected.
test = B / 'test-linked-residency.o'
argv = list(recipe)
argv[argv.index('-c') + 1] = str(R / 'tools/qualification/test-ssm-group8-linked-residency.cpp')
argv[argv.index('-o') + 1] = str(test)
argv.insert(argv.index('-c'), '-UNDEBUG')
run('compile-linked-interceptor', argv, cwd=row['directory'])
link = [recipe[0], '--hip-link', '--offload-arch=gfx1151', '-Wl,--wrap=hipFuncGetAttributes',
        test, resident, R / archives['model']['path'], R / archives['matrix']['path'],
        R / archives['core']['path'], '-L/opt/rocm/lib', '-Wl,-rpath,/opt/rocm/lib',
        '-lamdhip64', '-ldl', '-lpthread', '-o', B / 'test-linked-residency']
run('link-actual-interceptor', link)
run('test-actual-linked-bridge', [B / 'test-linked-residency'])
old_resident = B / 'old-residency.hip.o'
old_resident.write_bytes(subprocess.check_output(['ar', 'p', R / old['archives']['model']['path'], resident.name]))
mutant = [old_resident if x == resident else B / 'test-old-key-mutant' if x == B / 'test-linked-residency' else x for x in link]
run('link-actual-old-key-mutant', mutant)
run('reject-actual-old-key-mutant', [B / 'test-old-key-mutant'], expected=-6)
for pin in [*old['archives'].values(), *old['binaries'].values(), old['qualified_object']]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
sources = {name: sha(R / name) for name in old['source_sha256']}
sources['tools/qualification/test-ssm-group8-linked-residency.cpp'] = sha(R / 'tools/qualification/test-ssm-group8-linked-residency.cpp')
result = dict(old, passed=True, GPU_used=False, model_inference=False,
    performance_assessed=False, model_GPU_fix_verified=False, actual_PP_TG_measured=False,
    source_delta='HIP function lookup uses saved handle address instead of stored launch stub',
    source_sha256=sources, commands=commands, binaries=binaries, archives=archives, link_commands=links,
    host_residency_object=dict(path=str(resident.relative_to(R)), sha256=sha(resident)),
    actual_public_compile_commands=dict(old['actual_public_compile_commands'], residency=dict(row, output=str(resident))),
    compiler_key_proof_sha256=sha(H / 'compiler-key-proof.json'),
    actual_linked_interceptor_passed=True, actual_old_key_mutant_rejected=True,
    all_other_archive_members_exact=True, all38_GPU_images_and_same_fatbin_exact=True,
    numerical_GPU_objects_recompiled=False, normal_default_changed=False,
    failed_R699_preserved=True, predecessor_failure_strong_sha256=failure['strong_sha256'],
    predecessor_failure_release_sha256=failure['release_sha256'], future_grant=False)
(H / 'build-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, host_CTests=14,
    actual_old_bridge_rejected=True, numerical_images_unchanged=True, model_fix_GPU_verified=False)), flush=True)
