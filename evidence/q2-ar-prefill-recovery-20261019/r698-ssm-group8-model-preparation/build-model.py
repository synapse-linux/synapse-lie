# SPDX-License-Identifier: MIT
"""Build actual public-target host/import objects, then link the current parent."""
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from elftools.elf.elffile import ELFFile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
B = R / 'build/ssm-group8-model-r698'
read = lambda p: json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
assert all(os.environ.get(k) == '-1' for k in ['ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
assert read(H / 'host-tests.json')['passed'] and read(H / 'host-r2-thermal/result.json')['exit_code'] == 0
qualified = read(E / 'r696-ssm-grid8-preparation/static-audit.json')
component = read(E / 'r697-ssm-grid8-component/result.json')
assert component['passed'] and component['decision'] == 'POSITIVE_COMPONENT_RETAIN_MODEL_GATE_PENDING'
assert read(E / 'r697-ssm-grid8-component/publication-verification.json')['passed']
parent = read(E / 'r654-ssm-grid4-normal-preparation/build-receipt.json')
for pin in [*parent['archives'].values(), *parent['binaries'].values()]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
native = R / 'build/ssm-grid4-normal-r654/f16_projection.hip.o'
candidate = R / qualified['object']['path']
assert sha(native) == 'a96d86160d8928cb31452f97c82ccb9cedc9aeea592dd9638785e6ae255cfdee'
assert sha(candidate) == qualified['object']['sha256']
B.mkdir(exist_ok=True)
(B / 'tmp').mkdir(exist_ok=True)
os.environ['TMPDIR'] = str(B / 'tmp')
source = B / 'source'
if not source.exists():
    shutil.copytree(R / 'build/iq2-header-reuse-binding-r674/source', source)
executor = source / 'src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
executor.write_bytes((R / 'build/iq2-header-reuse-model-contract-r674/executor.cpp.native').read_bytes())
commands = []
def run(label, argv, cwd=R, expected=0):
    argv = list(map(str, argv))
    with (H / (label + '.log')).open('xb') as f:
        code = subprocess.run(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=900).returncode
    commands.append(dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=code, expected_exit_code=expected))
    (H / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    print(json.dumps(dict(completed=label, actual_exit_code=code)), flush=True)
    if code != expected:
        print((H / (label + '.log')).read_text()[-5000:], flush=True)
        raise SystemExit(code or 1)
    return code

runtime = B / 'runtime'
run('configure-public-runtime', ['cmake', '-G', 'Ninja', '-S', R / 'cmake/gufo-runtime', '-B', runtime,
    '-DGUFO_SOURCE=' + str(source), '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DLIE_HIP_ARCHITECTURE=gfx1151', '-DENGINE_ENABLE_HIP=ON',
    '-DLIE_QWEN_Q2_OPTIMIZED=ON', '-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF',
    '-DLIE_QWEN_SSM_GROUP8_MODEL_SCREEN=ON',
    '-DLIE_QWEN_SSM_GROUP8_NATIVE_OBJECT=' + str(native),
    '-DLIE_QWEN_SSM_GROUP8_QUALIFIED_OBJECT=' + str(candidate),
    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DCMAKE_BUILD_TYPE=RelWithDebInfo'])
rows = read(runtime / 'compile_commands.json')
selected = {}
for role, ending in [('submit', '/qwen_ssm_group8_submit.c'),
                     ('residency', '/ssm_group8_residency.hip')]:
    row, = [x for x in rows if x['file'].endswith(ending)]
    argv = shlex.split(row['command'])
    assert '-DLIE_QWEN_SSM_GROUP8_MODEL_SCREEN=1' in argv
    if role == 'submit':
        assert '-std=c17' in argv
    else:
        assert '--offload-host-only' in argv
    selected[role] = row
    selected[role]['output'] = argv[argv.index('-o') + 1]
assert not any(x['file'].endswith(('/f16_projection.hip', '/attention_fixed_surface.hip', '/hc-up-panel-view.hip', '/output-fixed-probe.hip')) for x in rows)
native_bound = runtime / 'lie-ssm-group8/f16_projection.hip.o'
private_bound = runtime / 'lie-ssm-group8/ssm-group8-qualified.o'
outputs = [str(native_bound.relative_to(runtime)), str(private_bound.relative_to(runtime))]
outputs += [x['output'] for x in selected.values()]
run('build-public-target-host-imports', ['cmake', '--build', runtime, '-j', '2', '--target', *outputs])
objects = {role: runtime / x['output'] for role, x in selected.items()}
for path in [*objects.values(), native_bound, private_bound]:
    assert path.is_file(), path
with objects['residency'].open('rb') as f:
    section = ELFFile(f).get_section_by_name('.hip_fatbin')
    assert section is None or section.data_size == 0
names = subprocess.check_output(['nm', '-g', '--defined-only', private_bound], text=True)
assert not any(line.split()[-1].startswith('lie_hip_qwen_') for line in names.splitlines())
assert ' lie_qualify_ssm_grid8\n' in names and ' lie_ssm_group8_host_handle\n' in names
names = subprocess.check_output(['nm', '-g', '--defined-only', native_bound], text=True)
assert ' lie_hip_qwen_f16_ssm_variant_retained\n' in names and ' lie_hip_qwen_f16_ssm_variant\n' not in names
with native.open('rb') as f, native_bound.open('rb') as g:
    a, b = ELFFile(f), ELFFile(g)
    for section in a.iter_sections():
        if section.name.startswith('.text'):
            assert section.data() == b.get_section_by_name(section.name).data()
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
for role, original, transformed in [('native', native, native_bound), ('qualified', candidate, private_bound)]:
    old = extract_codeobjects(original, H / (role + '-original-images'))
    new = extract_codeobjects(transformed, H / (role + '-bound-images'))
    assert len(old) == len(new) == 1 and sha(old[0]) == sha(new[0])
# The exported data alias must still point at the exact original HIP stub.
from elftools.elf.relocation import RelocationSection
handle_proofs=[]
for path,name in [(candidate,qualified['symbols']['candidate']),(private_bound,'lie_ssm_group8_host_handle')]:
    with path.open('rb') as stream:
        elf=ELFFile(stream);syms=elf.get_section_by_name('.symtab')
        handle,=[sym for sym in syms.iter_symbols() if sym.name==name]
        assert handle['st_info']['type']=='STT_OBJECT' and handle['st_size']==8
        assert handle['st_info']['bind']==('STB_LOCAL' if path==candidate else 'STB_GLOBAL')
        stub,=[sym for sym in syms.iter_symbols() if '__device_stub__DenseF16SsmGrid8Kernel' in sym.name]
        hits=[]
        for section in elf.iter_sections():
            if isinstance(section,RelocationSection) and section['sh_info']==handle['st_shndx']:
                for reloc in section.iter_relocations():
                    if reloc['r_offset']==handle['st_value']:
                        target=syms.get_symbol(reloc['r_info_sym'])
                        assert reloc['r_info_type']==1 and target['st_shndx']==stub['st_shndx']
                        assert target['st_value']+reloc['r_addend']==stub['st_value']
                        hits.append(dict(stub_symbol=stub.name,stub_value=stub['st_value'],relocation_type=1))
        assert len(hits)==1
        handle_proofs.append(dict(path=str(path.relative_to(R)),handle_symbol=name,
            size=8,bind=handle['st_info']['bind'],exact_original_stub=hits[0]))
archives = {}
for role in ['core', 'matrix', 'model']:
    original = R / parent['archives'][role]['path']
    destination = B / original.name
    run('copy-' + role, ['cp', '--reflink=auto', original, destination])
    additions = [] if role != 'model' else [native_bound, private_bound, objects['submit'], objects['residency']]
    run('bind-' + role, ['ar', 'r', destination, *additions])
    before = subprocess.check_output(['ar', 't', original], text=True).splitlines()
    after = subprocess.check_output(['ar', 't', destination], text=True).splitlines()
    expected = before + [x.name for x in additions if x.name not in before]
    assert after == expected
    for name in before:
        if role == 'model' and name == 'f16_projection.hip.o':
            continue
        assert subprocess.check_output(['ar', 'p', original, name]) == subprocess.check_output(['ar', 'p', destination, name]), (role, name)
    archives[role] = dict(path=str(destination.relative_to(R)), sha256=sha(destination),
        changed_members=['f16_projection.hip.o'] if role == 'model' else [],
        added_members=[x.name for x in additions if x.name not in before], other_existing_members_exact=True)
mapping = {str(R / parent['archives'][role]['path']): str(R / pin['path']) for role, pin in archives.items()}
binaries, links, fatbins = {}, {}, {}
for role, recipe in parent['link_commands'].items():
    argv = [mapping.get(x, x.replace(str(R / 'build/ssm-grid4-normal-r654'), str(B))) for x in recipe['argv']]
    run('link-' + role, argv, recipe['cwd'])
    binary = Path(argv[argv.index('-o') + 1])
    linkmap = (B / (role + '-link.map')).read_text()
    for obj in [native_bound, private_bound, objects['submit'], objects['residency']]:
        assert str(R / archives['model']['path']) + '(' + obj.name + ')' in linkmap, (role, obj.name)
    assert 'lie_qwen_ssm_grid4_fixed_plan' in linkmap and 'lie_qualify_ssm_grid8' in linkmap
    with binary.open('rb') as f:
        fatbins[role] = hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
    run('masked-' + role, [binary, '--help'] if role == 'server' else [binary, '--suite', 'core', '--build-info'])
    binaries[role] = dict(path=str(binary.relative_to(R)), sha256=sha(binary))
    links[role] = dict(argv=argv, cwd=recipe['cwd'])
assert len(set(fatbins.values())) == 1
before = extract_codeobjects(R / parent['binaries']['bench']['path'], H / 'normal-complete-images')
after = extract_codeobjects(R / binaries['bench']['path'], H / 'screen-complete-images')
private, = extract_codeobjects(private_bound, H / 'private-images')
assert Counter(sha(x) for x in after) == Counter(sha(x) for x in before) + Counter([sha(private)])
assert len(before) == 37 and len(after) == 38 and sha(private) == qualified['image']['sha256']
for pin in [*parent['archives'].values(), *parent['binaries'].values()]:
    assert sha(R / pin['path']) == pin['sha256']
sources = ['include/lie/hip_qwen_ssm_group8_model.h', 'src/models/qwen_ssm_group8_submit.c',
    'kernels/hip/qwen_flash/ssm_group8_residency.hip', 'cmake/qwen-ssm-group8-model.cmake',
    'cmake/gufo-runtime/CMakeLists.txt', 'tests/test_qwen_ssm_group8_model.c',
    'tests/test_qwen_ssm_group8_residency.cpp', 'tools/qualification/ssm_group8_model/CMakeLists.txt']
result = dict(passed=True, GPU_used=False, performance_assessed=False, model_inference=False,
    normal_default_changed=False, selected_R654_unchanged=True, CPU_CTests=14,
    actual_public_runtime_target_host_objects_built=True, public_numerical_sources_not_recompiled=True,
    shared_C17_model_entry=True, shared_bench_server_captured_fatbin=True,
    all37_normal_images_exact=True, full_qualified_image_exact=True, no_extra_residency_device_module=True,
    native_AR_tail_other_shapes_preserved=True, eligible_module_residency_both_arms=True,
    normal_host_text_unchanged_symbol_rename_only=True, unused_qualifier_native_exports_localized=True,
    clean_full_product_build_claimed=False, actual_model_GPU_launch_verified=False, saved_HIP_handle_relocation_verified=handle_proofs,
    diagnostic_environment='LIE_DIAG_SSM_GROUP8', candidate_feature_group=8,
    parent_normal='R654', source_sha256={name: sha(R / name) for name in sources},
    actual_public_compile_commands=selected, commands=commands, archives=archives,
    binaries=binaries, link_commands=links, shared_fatbin_sha256=next(iter(fatbins.values())),
    qualified_object=qualified['object'], qualified_image=qualified['image'],
    bound_normal_object=dict(path=str(native_bound.relative_to(R)), sha256=sha(native_bound)),
    bound_qualified_object=dict(path=str(private_bound.relative_to(R)), sha256=sha(private_bound)),
    host_residency_object=dict(path=str(objects['residency'].relative_to(R)), sha256=sha(objects['residency'])),
    actual_PP_TG_measured=False, goal_complete=False, MTP_paused=True, future_grant=False)
(H / 'build-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, binaries=binaries, all_images_exact=True, model_gate='pending')), flush=True)
