# SPDX-License-Identifier: MIT
"""Build shared HC model delivery and prove qualified machine-body identity."""
import ast
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from elftools.elf.elffile import ELFFile

R = Path.cwd()
H = Path(__file__).resolve().parent
E = H.parent
B = R / 'build/q2-hc-moe-balanced-model-r568'
read = lambda p: json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
assert read(H / 'CPU-thermal/result.json')['exit_code'] == 0
assert all(row['actual_exit_code'] == 0 for row in read(H / 'host-commands.json'))
parent = read(E / 'r509-hc-moe-normal-delivery-preparation/build-receipt.json')
previous = read(E / 'r502-hc-moe-issue-fence-model/build-receipt.json')
qualified = read(E / 'r566-hc-moe-balanced-preparation/ISA-proof.json')
gpu = read(R / 'docs/development/validation/qwen-hc-moe-balanced-component-2026-10-29.json')
assert gpu['passed'] and gpu['component_performance_qualified']
assert sha(R / qualified['image']['path']) == qualified['image']['sha256']
for pin in [*parent['binaries'].values(), parent['model_archive'],
            parent['core_archive'], parent['matrix_archive']]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
(B / 'tmp').mkdir(exist_ok=False)
(B / 'core').mkdir()
(B / 'matrix').mkdir()
os.environ['TMPDIR'] = str(B / 'tmp')
commands = []
def run(label, argv, cwd=R):
    argv = list(map(str, argv))
    with (H / (label + '.log')).open('xb') as out:
        code = subprocess.run(argv, cwd=cwd, stdout=out,
                              stderr=subprocess.STDOUT, timeout=600).returncode
    commands.append(dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=code))
    (H / 'build-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    print(label, code, flush=True)
    if code:
        raise SystemExit(code)

base = next(row['argv'] for row in parent['compiler_commands']
            if row['label'] == 'compile-normal-candidate')
for role, flag in [('normal', 0), ('matched', 1)]:
    argv = list(base)
    argv[argv.index('-o') + 1] = str(B / ('normal-hc.hip.o' if not flag else 'hc.hip.o'))
    argv.append('-DLIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC=' + str(flag))
    run('compile-' + role, argv)
core_recipe = read(E / 'r502-hc-moe-issue-fence-model/compile-core-owner.json')
matrix_recipe = next(row for row in previous['compiler_commands']
                     if row['label'] == 'compile-shared-C17-selector')
for role, recipe in [('core', core_recipe), ('matrix', matrix_recipe)]:
    argv = list(recipe['argv'])
    argv[argv.index('-o') + 1] = str(B / role / 'qwen_hc.c.o')
    run('compile-C17-' + role, argv, Path(recipe['cwd']))

sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
tool = Path('/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
spec = importlib.util.spec_from_file_location('isa', tool)
isa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(isa)
node = next(x for x in ast.parse((E / 'r155-ssm-input-late/isa-compare.py').read_text()).body
            if isinstance(x, ast.FunctionDef) and x.name == 'functions')
ns = {'struct': struct}
exec(compile(ast.Module(body=[node], type_ignores=[]), '<retained ELF function reader>', 'exec'), ns)
functions = ns['functions']
normal = extract_codeobjects(B / 'normal-hc.hip.o', H / 'normal-images')
matched = extract_codeobjects(B / 'hc.hip.o', H / 'matched-images')
assert len(normal) == len(matched) == 1
selected = R / parent['candidate_image_path']
assert sha(selected) == parent['candidate_image_sha256']
native_functions = functions(selected)
assert len(native_functions) == 24
assert functions(normal[0]) == native_functions
normal_md = {m['.name']: m for m in isa.metadata(normal)}
native_md = {m['.name']: m for m in isa.metadata([selected])}
matched_md = {m['.name']: m for m in isa.metadata(matched)}
assert normal_md == native_md and len(matched_md) == 25
matched_functions = functions(matched[0])
for name, body in native_functions.items():
    assert matched_functions[name] == body, name
    assert matched_md[name] == native_md[name], name
balanced = next(name for name in matched_md if 'HcMoeBalancedPrepareKernel' in name)
qualified_image = R / qualified['image']['path']
qualified_md = {m['.name']: m for m in isa.metadata([qualified_image])}
assert matched_md[balanced] == qualified_md[balanced]
assert function_extent(matched[0], balanced)[1:] == function_extent(qualified_image, balanced)[1:]

normal_host = functions(B / 'normal-hc.hip.o')
selected_host = functions(R / 'build/q2-hc-moe-normal-candidate-r509/hc.hip.o')
public = [name for name in selected_host if name.startswith('lie_hip_qwen_')]
assert len(public) == 20 and all(normal_host[n] == selected_host[n] for n in public)
matched_host = functions(B / 'hc.hip.o')
changed_host = [n for n in public if matched_host[n] != selected_host[n]]
assert changed_host == ['lie_hip_qwen_hc_moe_register_even'], changed_host
assert b'LIE_DIAG_HC_MOE_BALANCED' not in (B / 'normal-hc.hip.o').read_bytes()

archives = {}
for role, pin, member, obj in [
    ('model', parent['model_archive'], 'hc.hip.o', B / 'hc.hip.o'),
    ('core', parent['core_archive'], 'qwen_hc.c.o', B / 'core/qwen_hc.c.o'),
    ('matrix', parent['matrix_archive'], 'qwen_hc.c.o', B / 'matrix/qwen_hc.c.o'),
]:
    old = R / pin['path']
    archive = B / old.name
    run('copy-' + role, ['cp', '--reflink=auto', old, archive])
    run('replace-' + role, ['ar', 'r', archive, obj])
    members = subprocess.check_output(['ar', 't', old], text=True).splitlines()
    assert members == subprocess.check_output(['ar', 't', archive], text=True).splitlines()
    changed = [name for name in members if subprocess.check_output(['ar', 'p', old, name])
               != subprocess.check_output(['ar', 'p', archive, name])]
    assert changed == [member], (role, changed)
    if role != 'model':
        old_obj = H / ('selected-' + role + '-qwen_hc.c.o')
        old_obj.write_bytes(subprocess.check_output(['ar', 'p', old, member]))
        old_functions, new_functions = functions(old_obj), functions(obj)
        assert all(new_functions[name] == body for name, body in old_functions.items())
        assert set(new_functions) - set(old_functions) == {'lie_qwen_hc_moe_balanced_select'}
    archives[role] = dict(path=str(archive.relative_to(R)), sha256=sha(archive),
                          changed_members=changed)

replacements = {str(R / parent[key]['path']): str(R / archives[role]['path'])
                for role, key in [('model', 'model_archive'), ('core', 'core_archive'),
                                  ('matrix', 'matrix_archive')]}
parent_build = R / 'build/q2-hc-moe-normal-candidate-r509'
binaries, links, fatbins, identities = {}, {}, {}, {}
for role, recipe in parent['link_commands'].items():
    argv = [replacements.get(x, x.replace(str(parent_build), str(B))) for x in recipe['argv']]
    run('link-' + role, argv, Path(recipe['cwd']))
    out = Path(argv[argv.index('-o') + 1])
    mapping = (B / (role + '-link.map')).read_text()
    for needle in [str(R / archives['model']['path']) + '(hc.hip.o)',
                   str(R / archives['core']['path']) + '(qwen_hc.c.o)',
                   'lie_qwen_hc_moe_balanced_select', 'HcMoeBalancedPrepareKernel',
                   'HcMoeHalfIssueFenceKernel']:
        assert needle in mapping, needle
    assert str(R / archives['matrix']['path']) + '(qwen_hc.c.o)' not in mapping
    with out.open('rb') as f:
        fatbins[role] = hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
    binaries[role] = dict(path=str(out.relative_to(R)), sha256=sha(out))
    links[role] = dict(argv=argv, cwd=recipe['cwd'])
    run('masked-' + role, [out, '--help'] if role == 'server' else
        [out, '--suite', 'core', '--build-info'])
    if role != 'server':
        identities[role] = read(H / ('masked-' + role + '.log'))
        assert identities[role] == parent['masked_preflight_identities'][role]
    entry = subprocess.check_output(['objdump', '-d',
        '--disassemble=lie_hip_qwen_hc_moe_register_even', out], text=True)
    for needle in ['<lie_qwen_hc_moe_balanced_select>', 'HcMoeBalancedPrepareKernel',
                   'HcMoeHalfIssueFenceKernel']:
        assert needle in entry, needle
    (H / ('linked-' + role + '-entry.asm')).write_text(entry)
assert len(set(fatbins.values())) == 1
old_images = extract_codeobjects(R / parent['binaries']['bench']['path'], H / 'selected-images')
new_images = extract_codeobjects(R / binaries['bench']['path'], H / 'linked-images')
assert len(old_images) == len(new_images) == 36
oc, nc = Counter(map(sha, old_images)), Counter(map(sha, new_images))
assert sum((oc - nc).values()) == sum((nc - oc).values()) == 1
assert sha(matched[0]) in nc
for pin in [*parent['binaries'].values(), parent['model_archive'],
            parent['core_archive'], parent['matrix_archive']]:
    assert sha(R / pin['path']) == pin['sha256']
sources = ['include/lie/qwen_hc_moe_next.h', 'src/models/qwen_hc.c',
           'kernels/hip/qwen_flash/hc.hip', 'kernels/hip/qwen_flash/hc_moe_model_entry.inc',
           'kernels/hip/qwen_flash/hc_moe_half_body.inc', 'kernels/hip/qwen_flash/hc_moe_balanced.hpp',
           'kernels/hip/qwen_flash/hc_moe_balanced_map.h', 'kernels/hip/qwen_flash/hc_moe_balanced_prepare.inc',
           'cmake/gufo-runtime/CMakeLists.txt', 'cmake/qwen-matrix.cmake']
record = dict(passed=True, GPU_used=False, model_inference=False, normal_default_changed=False,
    private_matched_model_only=True, balanced_variant='hc.moe.balanced.prepare.v1',
    actual_model_launch_verified=False, model_performance_measured=False,
    shared_bench_server_captured=True, old24_GPU_functions_and_full_metadata_exact=True,
    balanced_GPU_function_and_metadata_exact_to_R567=True,
    other35_complete_GPU_images_exact=True, old_C17_core_and_matrix_functions_exact=True,
    all20_normal_public_numerical_entries_exact=True, matched_public_entry_changes=changed_host,
    original_outer_phase_context_and_tensor_bindings_unchanged=True,
    original_formats_preserved=True, new_precision_narrowing=False,
    source_sha256={name: sha(R / name) for name in sources}, commands=commands,
    binaries=binaries, link_commands=links, archives=archives,
    candidate_image=dict(path=str(matched[0].relative_to(R)), sha256=sha(matched[0])),
    candidate_kernel_symbol=balanced, qualified_R567_image_sha256=sha(qualified_image),
    shared_fatbin_sha256=fatbins['bench'], masked_preflight_identities=identities,
    inherited_build_info_is_not_new_source_identity=True,
    selected_normal_binaries_unchanged=parent['binaries'], MTP_optimization_paused=True,
    future_grant=False)
(H / 'build-receipt.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, binaries=binaries,
                      exact_qualified_balanced_body=True)), flush=True)
