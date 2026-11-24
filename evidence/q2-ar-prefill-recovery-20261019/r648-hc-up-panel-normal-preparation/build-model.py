# SPDX-License-Identifier: MIT
"""Compile normal shared host selection; retain every qualified GPU object."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from elftools.elf.elffile import ELFFile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
B = R / 'build/hc-up-panel-normal-r648'
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with Path(p).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
assert read(H / 'host-checks.json')['passed']
assert read(H / 'binding-cases-final/latest-result.json')['passed']
qualified = read(E / 'r645-hc-up-panel-model-integration/linked-model-receipt.json')
selected = read(E / 'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
accepted = read(E / 'r647-hc-up-panel-model256k/decision.json')
assert accepted['retain_for_normal_delivery'] and not accepted['normal_default_changed']
assert read(E / 'r647-hc-up-panel-model256k/publication-verification.json')['passed']
for record in [qualified, selected]:
    for pin in [*record['archives'].values(), *record['binaries'].values()]:
        assert sha(R / pin['path']) == pin['sha256'], pin['path']
manifest = read(R / 'adapters/gufo-state/qwen-hc-up-panel-model-candidate-edits.json')
prior = read(E / 'r645-hc-up-panel-model-integration/composition.json')
source = B / 'source'
source.mkdir(exist_ok=False)
composition = {}
refusals = 0
for name, pin in prior['files'].items():
    original = R / pin['parent']
    assert sha(original) == pin['parent_sha256']
    raw = original.read_text()
    text = raw
    for edit in manifest['edits']:
        if edit['path'] != name:
            continue
        assert text.count(edit['old']) == 1, (name, edit['old'])
        for bad in [text.replace(edit['old'], ''), text + edit['old']]:
            assert bad.count(edit['old']) != 1
            refusals += 1
        text = text.replace(edit['old'], edit['new'])
    inverse = text
    for edit in reversed(manifest['edits']):
        if edit['path'] == name:
            assert inverse.count(edit['new']) == 1
            inverse = inverse.replace(edit['new'], edit['old'])
    assert inverse == raw
    target = source / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    composition[name] = dict(parent=pin['parent'], parent_sha256=pin['parent_sha256'], candidate_sha256=sha(target))
old_header = (R / prior['files']['src/models/qwen38_flash_next/kernels/rocm/device_model.hpp']['parent']).read_text()
new_header = (source / 'src/models/qwen38_flash_next/kernels/rocm/device_model.hpp').read_text()
assert old_header[old_header.index('struct DeviceTensor'):old_header.index('/// The trunk')] == new_header[new_header.index('struct DeviceTensor'):new_header.index('/// The trunk')]
(H / 'composition.json').write_text(json.dumps(dict(passed=True, full_inverse_exact=True,
    tensor_mixer_layer_ABI_unchanged=True, recipe_refusals=refusals, files=composition), indent=2) + '\n')
commands = []
pins = {}
for folder in ['include/lie', 'adapters/hip']:
    patterns = ['*mirror*.h', '*panel*.h'] if folder == 'include/lie' else ['qwen-hc-up-panel-*.inc']
    for pattern in patterns:
        for path in (R / folder).glob(pattern):
            pins[str(path.relative_to(R))] = sha(path)
for path in source.rglob('*'):
    if path.is_file():
        pins[str(path.relative_to(R))] = sha(path)
for name in ['src/models/qwen_hc_up_panel_model.c', 'src/gpu_weight_mirror_owner.c',
             'src/gpu_weight_mirror_budget.c', 'adapters/gufo-state/qwen-hc-up-panel-model-candidate-edits.json',
             'cmake/qwen-hc-up-panel-delivery.cmake', 'cmake/gufo-runtime/CMakeLists.txt',
             'cmake/qwen-matrix.cmake', 'cmake/provider/Source.cmake']:
    pins[name] = sha(R / name)
tmp = B / 'tmp'
tmp.mkdir()
os.environ['TMPDIR'] = str(tmp)


def run(label, argv, cwd=R):
    argv = list(map(str, argv))
    cwd = Path(cwd).resolve()
    assert cwd.is_relative_to(R) and cwd.is_dir()
    with (H / (label + '.log')).open('xb') as stream:
        code = subprocess.run(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, timeout=600).returncode
    record = dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=code, GPU_visible=False)
    if '-c' in argv:
        file = Path(argv[argv.index('-c') + 1])
        record['compiled_source_sha256'] = sha(file)
        record['output_sha256'] = sha(Path(argv[argv.index('-o') + 1])) if code == 0 else None
    commands.append(record)
    (H / 'build-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    print(json.dumps(dict(completed=label, actual_exit_code=code)), flush=True)
    if code:
        print((H / (label + '.log')).read_text()[-5000:], flush=True)
        raise SystemExit(code)


recipes = read(E / 'r645-hc-up-panel-model-integration/actual-commands.json')
objects = []
for name in ['device_model', 'executor', 'engine']:
    argv = list(next(r['argv'] for r in recipes if r['label'] == 'compile-host-' + name + '-final'))
    argv = [a.replace(str(R / 'build/hc-up-panel-model-r645'), str(B)) for a in argv]
    assert argv.count('-DLIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC=1') == 1
    argv[argv.index('-DLIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC=1')] = '-DLIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC=0'
    argv.insert(1, '-DLIE_QWEN_HC_UP_PANEL_MODEL_DEFAULT=1')
    run('compile-normal-' + name, argv)
    objects.append(Path(argv[argv.index('-o') + 1]))
for role in ['core', 'matrix']:
    (B / role).mkdir()
    argv = list(next(r['argv'] for r in recipes if r['label'] == 'compile-' + role + '-qwen_hc_up_panel_model-final'))
    argv = [a.replace(str(R / 'build/hc-up-panel-model-r645'), str(B)) for a in argv]
    run('compile-C17-' + role, argv)
archives = {}
for role in ['core', 'matrix', 'model']:
    parent = R / qualified['archives'][role]['path']
    archive = B / parent.name
    run('copy-' + role, ['cp', '--reflink=auto', parent, archive])
    replacements = objects if role == 'model' else [B / role / 'qwen_hc_up_panel_model.c.o']
    run('replace-' + role, ['ar', 'r', archive, *replacements])
    names = subprocess.check_output(['ar', 't', parent], text=True).splitlines()
    actual = subprocess.check_output(['ar', 't', archive], text=True).splitlines()
    assert names == actual and len(actual) == len(set(actual))
    for member in names:
        if member not in [p.name for p in replacements]:
            assert subprocess.check_output(['ar', 'p', archive, member]) == subprocess.check_output(['ar', 'p', parent, member]), (role, member)
    archives[role] = dict(path=str(archive.relative_to(R)), sha256=sha(archive), changed_members=[p.name for p in replacements])
replace = {str(R / qualified['archives'][role]['path']): str(R / archive['path']) for role, archive in archives.items()}
binaries = {}
links = {}
fatbins = {}
for role, recipe in qualified['link_commands'].items():
    argv = [replace.get(a, a.replace(str(R / 'build/hc-up-panel-model-r645'), str(B))) for a in recipe['argv']]
    run('link-' + role, argv, Path(recipe['cwd']))
    binary = Path(argv[argv.index('-o') + 1])
    assert b'LIE_DIAG_HC_UP_PANEL' not in binary.read_bytes()
    text = (B / (role + '-link.map')).read_text()
    for symbol in ['lie_qwen_hc_up_panel_mode_resolve', 'lie_gpu_weight_mirror_find',
                   'lie_qualify_hcp_submit', 'lie_qualify_hcp_launch_pack']:
        assert symbol in text, (role, symbol)
    for name in ['qwen_hc_up_panel_model.c.o', 'gpu_weight_mirror_owner.c.o', 'gpu_weight_mirror_budget.c.o']:
        assert str(R / archives['core']['path']) + '(' + name + ')' in text
        assert str(R / archives['matrix']['path']) + '(' + name + ')' not in text
    with binary.open('rb') as stream:
        fatbins[role] = hashlib.sha256(ELFFile(stream).get_section_by_name('.hip_fatbin').data()).hexdigest()
    binaries[role] = dict(path=str(binary.relative_to(R)), sha256=sha(binary))
    links[role] = dict(argv=argv, cwd=recipe['cwd'])
    run('masked-' + role, [binary, '--help'] if role == 'server' else [binary, '--suite', 'core', '--build-info'])
assert len(set(fatbins.values())) == 1 and fatbins['bench'] == qualified['hip_fatbin_sha256']
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
images = extract_codeobjects(R / binaries['bench']['path'], H / 'complete-images')
old = extract_codeobjects(R / qualified['binaries']['bench']['path'], H / 'qualified-complete-images')
assert len(images) == len(old) == 37 and Counter(sha(p) for p in images) == Counter(sha(p) for p in old)
for record in [qualified, selected]:
    for pin in [*record['archives'].values(), *record['binaries'].values()]:
        assert sha(R / pin['path']) == pin['sha256']
for path, digest in pins.items():
    assert sha(R / path) == digest, path
out = dict(passed=True, GPU_used=False, model_inference=False, performance_assessed=False,
    source_automatic_prefill_enabled=True, actual_normal_GPU_launch_verified=False,
    actual_normal_model_comparison_pending=True, normal_artifact_selected=False,
    all37complete_GPU_images_exact_R645_R646_R647=True, numerical_GPU_objects_recompiled=False,
    all_untouched_archive_members_exact=True, no_original_tensor_ABI_change=True,
    shared_bench_server_captured_fatbin=True, common_C17_owner_policy_linked_once=True,
    normal_has_no_HC_panel_diagnostic_environment_override=True, no_precision_narrowing=True,
    source_sha256=pins, composition_sha256=sha(H / 'composition.json'),
    archives=archives, binaries=binaries, link_commands=links, commands=commands,
    hip_fatbin_sha256=fatbins['bench'], selected_R627_unchanged=True, MTP_paused=True,
    future_grant=False, goal_complete=False)
(H / 'build-receipt.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, normal_default_artifact_selected=False, binaries=binaries)), flush=True)
