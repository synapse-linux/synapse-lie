# SPDX-License-Identifier: MIT
"""Bind actual source, CPU tests, compiled callers and immutable GPU modules."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


build = read(H / 'build-receipt.json')
assert build['passed'] and not build['GPU_used']
for name, digest in build['source_sha256'].items():
    assert sha(R / name) == digest, name
for pin in [*build['archives'].values(), *build['binaries'].values()]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
composition = read(H / 'composition.json')
fresh = read(H / 'fresh-source-variant/identities.json')
assert len(fresh) == len(composition['files']) == 5
for name, pin in composition['files'].items():
    assert fresh[name] == pin['candidate_sha256']
    assert sha(H / 'fresh-source-variant' / name) == fresh[name]
    assert sha(R / 'build/hc-up-panel-normal-r648/source' / name) == fresh[name]
assert read(H / 'source-variant-complete-profile-thermal/result.json')['child_exit_code'] == 0
test = ET.parse(H / 'host-external-tests.xml').getroot()
assert test.get('failures') == '0' and test.get('errors', '0') == '0'
assert len(test.findall('testcase')) == 7
assert all(t.get('status') == 'run' and t.find('failure') is None for t in test.findall('testcase'))
assert sum('sanitized' in t.get('name') for t in test.findall('testcase')) == 3
assert read(H / 'host-thermal/result.json')['child_exit_code'] == 8
assert read(H / 'host-external-thermal/result.json')['child_exit_code'] == 0
assert 'LeakSanitizer does not work under ptrace' in (H / 'CTest.log').read_text()
binding = read(H / 'binding-cases-final/latest-result.json')
assert binding['passed'] and len(binding['cases']) == 10
assert binding['binding_source_sha256'] == sha(R / 'cmake/qwen-hc-up-panel-delivery.cmake')
assert binding['runtime_source_sha256'] == sha(R / 'cmake/gufo-runtime/CMakeLists.txt')
assert sum(r.get('expected_refusal', False) for r in binding['cases']) == 4
commands = read(H / 'build-commands.json')
compiled = [c for c in commands if '-c' in c['argv']]
assert len(compiled) == 5 and all(c['actual_exit_code'] == 0 for c in commands)
for c in compiled:
    argv = c['argv']
    assert sha(Path(argv[argv.index('-c') + 1])) == c['compiled_source_sha256']
    assert sha(Path(argv[argv.index('-o') + 1])) == c['output_sha256']
    if c['label'].startswith('compile-normal-'):
        assert '-DLIE_QWEN_HC_UP_PANEL_MODEL_DEFAULT=1' in argv
        assert '-DLIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC=0' in argv
assert sum(c['label'].startswith('masked-') for c in commands) == 3
parent = read(H.parent / 'r645-hc-up-panel-model-integration/linked-model-receipt.json')
assert build['hip_fatbin_sha256'] == parent['hip_fatbin_sha256']
sys.path.insert(0, str(R / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
actual = sorted((H / 'complete-images').glob('*.hsaco'))
reference = sorted((H / 'qualified-complete-images').glob('*.hsaco'))
assert len(actual) == len(reference) == 37
assert Counter(sha(p) for p in actual) == Counter(sha(p) for p in reference)
for pin in build['binaries'].values():
    assert b'LIE_DIAG_HC_UP_PANEL' not in (R / pin['path']).read_bytes()
selected = read(H.parent / 'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
for pin in [*selected['archives'].values(), *selected['binaries'].values()]:
    assert sha(R / pin['path']) == pin['sha256']
extra = ['CMakeLists.txt', 'tests/test_hc_up_panel_build_binding.py',
    'tests/qwen_hc_up_panel_delivery_policy.cmake', 'third_party/gufo/qwen-hc-up-panel-delivery.json',
    str((H / 'check-source-variant.cmake').relative_to(R)),
    str(Path(__file__).relative_to(R))]
result = dict(passed=True, GPU_used=False, model_inference=False, performance_assessed=False,
    CPU_CTests=7, ASan_UBSan_LSan=True, build_binding_cases=10, expected_binding_refusals=4,
    actual_host_source_compiles=5, shared_product_links_and_masked_preflights=3,
    full_current_normal_source_recipe_composed=True, all5fresh_host_sources_exactly_compiled=True,
    all37complete_GPU_images_byte_exact=True, numerical_GPU_objects_recompiled=False,
    normal_has_no_HC_panel_environment_override=True, common_C17_owner_and_phase_policy=True,
    initial_sandbox_LSan_failure_and_incomplete_composition_attempts_retained=True,
    source_sha256=dict(build['source_sha256'], **{p: sha(R / p) for p in extra}),
    build_receipt_sha256=sha(H / 'build-receipt.json'),
    actual_normal_GPU_launch_verified=False, actual_normal_model_comparison_pending=True,
    normal_artifact_selected=False, selected_R627_unchanged=True, MTP_paused=True,
    goal_complete=False, future_grant=False)
(H / 'preparation-verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ['passed', 'GPU_used', 'CPU_CTests',
    'build_binding_cases', 'actual_host_source_compiles', 'all37complete_GPU_images_byte_exact',
    'actual_normal_model_comparison_pending']}))
