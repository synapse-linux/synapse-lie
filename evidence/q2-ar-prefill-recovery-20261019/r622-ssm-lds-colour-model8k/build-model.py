# SPDX-License-Identifier: MIT
"""Link actual shared model clients to the immutable qualified Q8 GPU object."""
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

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
B = R / 'build/q2-ssm-lds-colour-model-r622'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
assert read(H / 'host-thermal/result.json')['exit_code'] == 0
assert all(x['actual_exit_code'] == 0 for x in read(H / 'host-commands.json'))
parent = read(E / 'r584-ssm-q8-buffer-normal-preparation/build-receipt.json')
qualified = read(R / 'docs/development/validation/qwen-ssm-lds-colour-preparation-2026-10-30.json')
component = read(R / 'docs/development/validation/qwen-ssm-lds-colour-component-r621-2026-10-30.json')
assert component['actual_fixture_exit_code']==0 and component['frozen_independent_review_exit_code']==1 and component['CPU_schema_recovery_passed'] and component['full_array_CPU_replay']
assert component['complete_operator_timing']['latency_delta_pct']<0 and component['complete_operator_timing']['improving_pairs']==6
assert not component['model_inference'] and not component['normal_default_changed']
pins = [*parent['binaries'].values(), *parent['archives'].values(), qualified['object']]
for pin in pins:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
commands = []


def run(label, argv, cwd=R):
    argv = list(map(str, argv))
    with (H / (label + '.log')).open('xb') as out:
        code = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, timeout=600).returncode
    commands.append(dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=code))
    (H / 'build-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    print(label, code, flush=True)
    if code:
        raise SystemExit(code)


B.mkdir(exist_ok=False)
for name in ['tmp', 'core', 'matrix']:
    (B / name).mkdir(exist_ok=False)
os.environ['TMPDIR'] = str(B / 'tmp')
source = R / qualified['object']['path']
gpu_object = B / 'f16_projection.hip.o'
# This renames one host C ABI definition and its relocations. The exact complete
# GPU image is independently checked below; no kernel compilation or linker wrap.
run('bind-retained-host-name', ['objcopy', '--redefine-sym',
    'lie_hip_qwen_f16_ssm_variant=lie_hip_qwen_f16_ssm_variant_retained', source, gpu_object])
entry = B / 'ssm-lds-colour-model-entry.o'
run('compile-model-entry', ['/usr/bin/c++', '-std=c++20', '-O2', '-g', '-DNDEBUG',
    '-Wall', '-Wextra', '-Werror', '-I' + str(R / 'include'), '-c',
    R / 'tools/qualification/ssm-lds-colour-model-entry.cpp', '-o', entry])
old_commands = read(E / 'r579-ssm-q8-buffer-model-preparation/build-receipt.json')['commands']
archives = {}
for role in ['core', 'matrix']:
    recipe = next(x for x in old_commands if x['label'] == 'compile-C17-' + role)
    argv = list(recipe['argv'])
    selector = B / role / 'qwen_ssm_component.c.o'
    argv[argv.index('-o') + 1] = str(selector)
    argv[-1] = str(R / 'src/models/qwen_ssm_component.c')
    run('compile-C17-' + role, argv, Path(recipe['cwd']))
    src = R / parent['archives'][role]['path']
    dst = B / src.name
    run('copy-' + role, ['cp', '--reflink=auto', src, dst])
    run('add-C17-' + role, ['ar', 'r', dst, selector])
    members = subprocess.check_output(['ar', 't', src], text=True).splitlines()
    assert subprocess.check_output(['ar', 't', dst], text=True).splitlines() == members + [selector.name]
    for name in members:
        assert subprocess.check_output(['ar', 'p', src, name]) == subprocess.check_output(['ar', 'p', dst, name]), (role, name)
    archives[role] = dict(path=str(dst.relative_to(R)), sha256=sha(dst), added_member=selector.name,
                          existing_members_byte_exact=len(members))

sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec = importlib.util.spec_from_file_location('output_model_isa',
    '/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(isa)
image = extract_codeobjects(gpu_object, H / 'model-object-images')
assert len(image) == 1
image = image[0]
assert sha(image) == qualified['image']['sha256']
selected_obj = H / 'selected-f16_projection.hip.o'
selected_archive = R / parent['archives']['model']['path']
selected_obj.write_bytes(subprocess.check_output(['ar', 'p', selected_archive, 'f16_projection.hip.o']))
selected_image = extract_codeobjects(selected_obj, H / 'selected-object-images')[0]
old_md = {x['.name']: x for x in isa.metadata([selected_image])}
new_md = {x['.name']: x for x in isa.metadata([image])}
assert len(old_md) == 25 and len(new_md) == 26
for name in old_md:
    assert old_md[name] == new_md[name], (name, 'metadata')
    assert function_extent(selected_image, name)[1:] == function_extent(image, name)[1:], (name, 'instructions')
node = next(n for n in ast.parse((E / 'r155-ssm-input-late/isa-compare.py').read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == 'functions')
scope = dict(struct=struct)
exec(compile(ast.Module(body=[node], type_ignores=[]), '<retained host ELF reader>', 'exec'), scope)
functions = scope['functions']
before_host = functions(selected_obj)
after_host = functions(gpu_object)
public = [n for n in before_host if n.startswith('lie_hip_qwen_')]
assert len(public) == 12
for name in public:
    mapped = 'lie_hip_qwen_f16_ssm_variant_retained' if name == 'lie_hip_qwen_f16_ssm_variant' else name
    assert before_host[name] == after_host[mapped], (name, 'host instructions')
run('model-entry-disassembly', ['objdump', '-dr', entry])
disassembly = (H / 'model-entry-disassembly.log').read_text()
for name in ['lie_qwen_ssm_prefill_component_plan', 'lie_qualify_ssm_lds_colour', 'lie_hip_qwen_f16_ssm_variant_retained']:
    assert name in disassembly, name
run('selected-caller-symbols', ['nm', '-A', '-u', selected_archive])
callers = (H / 'selected-caller-symbols.log').read_text()
assert any('kernels.hip.cpp.o:' in line and line.endswith(' lie_hip_qwen_f16_ssm_variant')
           for line in callers.splitlines())

archive = B / selected_archive.name
run('copy-model', ['cp', '--reflink=auto', selected_archive, archive])
run('bind-model-entry', ['ar', 'r', archive, gpu_object, entry])
members = subprocess.check_output(['ar', 't', selected_archive], text=True).splitlines()
assert subprocess.check_output(['ar', 't', archive], text=True).splitlines() == members + [entry.name]
for name in members:
    if name != gpu_object.name:
        assert subprocess.check_output(['ar', 'p', selected_archive, name]) == subprocess.check_output(['ar', 'p', archive, name]), name
archives['model'] = dict(path=str(archive.relative_to(R)), sha256=sha(archive),
    changed_members=[gpu_object.name], added_member=entry.name,
    all_other_existing_members_byte_exact=True)
parent_build = R / 'build/q2-ssm-q8-buffer-normal-r584'
replacements = {str(R / parent['archives'][role]['path']): str(R / archives[role]['path'])
                for role in archives}
binaries, links, identities, fatbins = {}, {}, {}, {}
for role, recipe in parent['link_commands'].items():
    argv = [replacements[x] if x in replacements else x.replace(str(parent_build), str(B)) for x in recipe['argv']]
    run('link-' + role, argv, Path(recipe['cwd']))
    out = Path(argv[argv.index('-o') + 1])
    linkmap = (B / (role + '-link.map')).read_text()
    for text in [str(archive) + '(f16_projection.hip.o)', str(archive) + '(ssm-lds-colour-model-entry.o)',
                 str(B / 'libgufo_core.a') + '(qwen_ssm_component.c.o)']:
        assert text in linkmap, text
    assert str(B / 'liblie_qwen_matrix.a') + '(qwen_ssm_component.c.o)' not in linkmap
    with out.open('rb') as stream:
        fatbins[role] = hashlib.sha256(ELFFile(stream).get_section_by_name('.hip_fatbin').data()).hexdigest()
    binaries[role] = dict(path=str(out.relative_to(R)), sha256=sha(out))
    links[role] = dict(argv=argv, cwd=recipe['cwd'])
    run('masked-' + role, [out, '--help'] if role == 'server' else [out, '--suite', 'core', '--build-info'])
    identities[role] = (H / ('masked-' + role + '.log')).read_text()
assert len(set(fatbins.values())) == 1
before = extract_codeobjects(R / parent['binaries']['bench']['path'], H / 'selected-complete-images')
after = extract_codeobjects(R / binaries['bench']['path'], H / 'diagnostic-complete-images')
want = Counter(sha(p) for p in before)
want[sha(selected_image)] -= 1
if want[sha(selected_image)] == 0:
    del want[sha(selected_image)]
want[sha(image)] += 1
assert Counter(sha(p) for p in after) == want and len(before) == len(after) == 36
for pin in pins:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
sources = ['include/lie/qwen_ssm_component.h', 'src/models/qwen_ssm_component.c',
    'tools/qualification/ssm-lds-colour-probe.h', 'tools/qualification/ssm-lds-colour-model-entry.cpp',
    'tools/qualification/test-ssm-tap-cache-model-entry.cpp', 'tools/qualification/ssm_tap_cache_model/CMakeLists.txt',
    'src/models/qwen_ssm_tap_cache.c','include/lie/qwen_ssm_tap_cache.h','cmake/qwen-matrix.cmake']
record = dict(passed=True, GPU_used=False, model_inference=False, normal_default_changed=False,
    actual_model_launch_verified=False, model_performance_measured=False, same_binary_OFF_ON=True,
    diagnostic_environment='LIE_DIAG_SSM_LDS_COLOUR', unset_or_invalid_is_OFF=True,
    shared_C17_selector=True, exact_measured_rows=2048, M=16384, K=2560,
    nonoverlap_and_checked_span_required=True, no_pointer_dereference_in_selector=True,
    qualified_numerical_object_recompiled=False, host_symbol_renamed_only=True,
    linker_wrap_used=False, exact_R620_complete_26_function_image=True,
    old25_GPU_functions_and_full_metadata_exact=True, old12_native_host_entries_exact=True,
    other35_complete_GPU_images_exact=True, shared_bench_server_captured_fatbin=True,
    original_provider_members_and_existing_C17_archives_exact=True,
    native_AR_tail_other_shape_fallback_retained=True, failure_does_not_retry_native=True,
    source_sha256={p: sha(R / p) for p in sources},
    commands=commands, binaries=binaries, link_commands=links, archives=archives,
    numerical_object=dict(path=str(gpu_object.relative_to(R)), sha256=sha(gpu_object)),
    numerical_image=dict(path=str(image.relative_to(R)), sha256=sha(image)),
    graph_symbols=read(E / 'r621-ssm-lds-colour-component/window-plan.json')['graph_symbols'],
    metadata=new_md, shared_fatbin_sha256=next(iter(fatbins.values())),
    masked_preflight_identities=identities, inherited_build_info_is_not_new_source_identity=True,
    CPU_CTests=20, selected_R584_artifacts_unchanged=True, MTP_optimization_paused=True, future_grant=False)
(H / 'build-receipt.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, binaries=binaries,
    exact_qualified_numerical_image=True, original_model_gate_pending=True)), flush=True)
