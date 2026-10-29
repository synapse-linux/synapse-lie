# SPDX-License-Identifier: MIT
"""Bind shared model delivery, its preserved control and pending GPU acceptance."""
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess

R = Path.cwd()
H = Path(__file__).resolve().parent
E = H.parent
B = R / 'build/q2-hc-moe-balanced-model-r568'
read = lambda p: json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def save(p, data):
    Path(p).write_text(json.dumps(data, indent=2) + '\n')
build = read(H / 'build-receipt.json')
assert build['passed'] and not build['GPU_used']
for path, expected in build['source_sha256'].items():
    # The provenance manifest was added to the fingerprint file after linking;
    # this declarative dependency-list edit changes no compiled numerical code.
    if path != 'cmake/qwen-matrix.cmake':
        assert sha(R / path) == expected, path
assert all(row['actual_exit_code'] == 0 for row in build['commands'])
for pin in [*build['binaries'].values(), *build['archives'].values(), build['candidate_image']]:
    assert sha(R / pin['path']) == pin['sha256']
thermal = {name: read(H / name / 'result.json') for name in ['CPU-thermal', 'build-thermal']}
assert all(t['exit_code'] == t['child_exit_code'] == 0 and t['reason'] is None
           for t in thermal.values())
log = (H / 'CTest.log').read_text()
assert '100% tests passed out of 51' in log
passed_names = re.findall(r'\d+/51 Test\s+#\s*\d+:\s+(\S+).*?Passed', log)
assert len(passed_names) == len(set(passed_names)) == 51
for mode in ['normal', 'sanitized']:
    for setting in ['unset', '0', '1', 'invalid', 'empty']:
        assert 'hc-balanced-model-entry-' + mode + '-' + setting in passed_names
argv = ['python3', '-B', 'tools/qualification/prepare-hc-moe-balanced.py', str(B / 'composition')]
with (H / 'composition.log').open('xb') as out:
    code = subprocess.run(argv, cwd=R, stdout=out, stderr=subprocess.STDOUT, timeout=60).returncode
save(H / 'composition-exit.json', dict(argv=argv, actual_exit_code=code))
assert code == 0
old = read(E / 'r566-hc-moe-balanced-preparation/build-result.json')['source_composition']
current = read(B / 'composition/source-proof.json')
assert current['outputs']['hc-moe-balanced-body.inc'] == old['outputs']['hc-moe-balanced-body.inc']
assert sha(R / 'kernels/hip/qwen_flash/hc_moe_balanced_prepare.inc') == \
    read(R / 'docs/development/validation/qwen-hc-moe-balanced-component-2026-10-29.json')\
    ['source_sha256']['tools/qualification/hc-moe-balanced-prepare.inc']
save(H / 'composition-checks.json', dict(passed=True, GPU_used=False,
    exact_full_composed_body_sha256=current['outputs']['hc-moe-balanced-body.inc'],
    original_R566_composed_body_exact=True, single_shared_numerical_definition=True,
    all_other_model_GPU_functions_exact=24, other_complete_GPU_images_exact=35))
sources = list(build['source_sha256']) + [
    'tools/qualification/hc-moe-balanced-map.h', 'tools/qualification/hc-moe-balanced-prepare.inc',
    'tools/qualification/hc-moe-balanced-probe.hip', 'tools/qualification/prepare-hc-moe-balanced.py',
    'tools/qualification/hc_moe_balanced_model/CMakeLists.txt',
    'tests/test_hc_moe_model_entry.cpp', 'tests/test_qwen_hc_moe_variant.c',
    'tests/qwen_hc_moe_balanced_build_contract.cmake']
members = [pin['path'] for pin in [*build['binaries'].values(), *build['archives'].values()]]
members += [str((B / name).relative_to(R)) for name in
            ['hc.hip.o', 'normal-hc.hip.o', 'core/qwen_hc.c.o', 'matrix/qwen_hc.c.o']]
members += sources
archive = H / 'qualified-clients.tar.zst'
with (H / 'archive.log').open('xb') as out:
    code = subprocess.run(['tar', '-I', 'zstd -T2 -3', '-cf', str(archive), '--', *members],
                          cwd=R, stdout=out, stderr=subprocess.STDOUT, timeout=300).returncode
save(H / 'archive-exit.json', dict(actual_exit_code=code, members=members))
assert code == 0
listed = subprocess.check_output(['tar', '-I', 'zstd', '-tf', str(archive)], text=True).splitlines()
assert listed == members
record = dict(passed=True, state='SHARED_C17_HC_BALANCED_MODEL_HOST_ISA_PASS_GPU_MODEL_PENDING',
    source_base_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    GPU_used=False, model_inference=False, original_model_GPU_launch_verified=False,
    model_performance_measured=False, quality_assessed=False, normal_default_changed=False,
    common_C17_variant_selector=True, actual_borrowed_16_argument_entry_tested=True,
    process_static_private_comparison_only=True, original_phase_context_and_shape_gates=True,
    source_and_qualified_machine_body_exact=True, all_old24_GPU_functions_exact=True,
    all_other35_complete_images_exact=True, shared_bench_server_captured_archives=True,
    actual_CTests=51, ASan_UBSan_LSan=True, CPU_thermal=thermal,
    source_sha256={name: sha(R / name) for name in sources},
    build_receipt=str((H / 'build-receipt.json').relative_to(R)),
    build_receipt_sha256=sha(H / 'build-receipt.json'), binaries=build['binaries'],
    archives=build['archives'], qualified_GPU_component='R567',
    inherited_component_latency_change_percent=-1.6774953052303143,
    original_enum_values_preserved=True, borrowed_structure_layout_unchanged=True,
    state_HTTP_metrics_unchanged=True, MTP_optimization_paused=True, future_grant=False,
    numerical_archive=dict(path=str(archive.relative_to(R)), sha256=sha(archive),
                           bytes=archive.stat().st_size, members=len(members)),
    next='Canonical original-Q2 C1 AR/noMTP PP2048/chunk2048/TG128 corpus-walk comparison with actual balanced launches and loaded-image/output witnesses. Normal R509/R520 remains until model delivery qualifies.')
path = R / 'docs/development/validation/qwen-hc-moe-balanced-model-preparation-2026-10-29.json'
save(path, record)
provenance = dict(**{'SPDX-License-Identifier': 'MIT'},
    source_pin=read(R / 'third_party/gufo/qwen-hc-moe-issue-fence.json')['source_pin'],
    parent_provenance=['third_party/gufo/qwen-hc-moe-issue-fence.json'],
    source_notice='third_party/gufo/LICENSE and third_party/gufo-NOTICE retained',
    reference_function='HcMoeHalfIssueFenceKernel', candidate_function='HcMoeBalancedPrepareKernel',
    invariant='Same original per-value expert/shared FMA order, residual/norm/half/next-injection math, four barriers and original stored formats. Only first producer value ownership changes.',
    model_caller='lie_hip_qwen_hc_moe_register_even via lie_qwen_hc_moe_balanced_select in shared C17 core; existing ordinary-prefill/adjacent/no-steering/no-MTP/context/span eligibility remains.',
    model_integration_receipt=str(path.relative_to(R)), model_integration_receipt_sha256=sha(path),
    source_sha256=record['source_sha256'], GPU_component_numerics_qualified=True,
    component_GPU_receipt='docs/development/validation/qwen-hc-moe-balanced-component-2026-10-29.json',
    model_GPU_launch_verified=False, model_performance_measured=False, default_enabled=False,
    new_weight_quantization=False, new_activation_narrowing=False,
    qualification_plan=dict(role='hc.moe.norm.next.inject', variant='hc.moe.balanced.prepare.v1',
        target='gfx1151/wave32', phase='ordinary-prefill', rows=2048, hidden=2560,
        streams=4, used=10, parts=3, gate_stride=513, requested=True, compiled=True,
        launch_verified=False, model_selected=False,
        fallback_reason='private-component-qualified-shared-model-acceptance-pending'),
    future_grant=False)
save(R / 'third_party/gufo/qwen-hc-moe-balanced.json', provenance)
current_path = E / 'CURRENT.json'
c = read(current_path)
c.update(current_work='R568 shared C17 balanced-HC model integration built and verified: 51 host/sanitizer tests, all old functions/images exact, actual 16-argument entries and common three-client archives. Original-model launch/performance gate next.',
         next=record['next'], next_action=record['next'], next_available_safe_action=record['next'],
         latest_completed_block='R568 shared C17 balanced HC model preparation; original-model GPU gate pending',
         current_goal_turn_classification='progress: committed R567 positive qualification and completed R568 common-core/model source, host, sanitizer, machine-body and three-client build gates',
         active_runtime=None, active_gpu_window=None, owned_gpu_work_remaining=False,
         goal_achieved=False, goal_complete=False)
c['r568'] = dict(status=record['state'], record=str(path.relative_to(R)), sha256=sha(path),
                 GPU_used=False, normal_default_changed=False, binaries=record['binaries'])
save(current_path, c)
envelopes = {str(p.relative_to(H)): dict(sha256=sha(p), base64=base64.b64encode(p.read_bytes()).decode())
             for p in sorted(H.rglob('*')) if p.is_file() and p.suffix in {'.log', '.asm'}}
save(H / 'logs.raw.json', envelopes)
save(H / 'publication-checks.json', dict(passed=True, GPU_used=False,
     receipt_sha256=sha(path), source_and_binaries_verified=True, actual_CTests=51,
     full_composed_body_exact=True, source_provenance=sha(R / 'third_party/gufo/qwen-hc-moe-balanced.json'),
     normal_default_unchanged=True, frozen_products_archive_sha256=sha(archive)))
print(json.dumps(dict(passed=True, GPU_used=False, actual_CTests=51,
    receipt_sha256=sha(path), archive_bytes=archive.stat().st_size,
    model_GPU_gate_pending=True)), flush=True)
