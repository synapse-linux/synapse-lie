# SPDX-License-Identifier: MIT
"""Record an admitted long-context method without claiming unfinished results."""
import base64
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


p = read(H / 'window-plan.json')
want = sha(H / 'window-plan.json')
assert want == '319ca6cfafa9b739b260fa01de06e23aa8831cf5e7de231917247786e1ca1fd0'
assert (H / 'window-plan.sha256').read_text().strip() == want
for name, digest in p['analysis_source_sha256'].items():
    assert sha(R / name) == digest, name
for name, digest in p['source_sha256'].items():
    assert sha(R / name) == digest, name
for name, path in p['local_inputs'].items():
    assert sha(R / path) == p['staged_sha256'][name], name
method = read(H / 'method-checks.json')
fresh = read(H / 'freeze-checks.json')
assert method['passed'] and len(method['negative_controls']) == 206
assert len(method['unchanged_owned_helpers']) == 24
assert method['all_declared_frontiers_and_complete_output_arrays_exercised']
assert fresh['passed'] and len(fresh['invalid_fresh_states_rejected']) == 21
assert read(H / 'method-thermal/result.json')['exit_code'] == 0
assert read(H / 'freeze-check-thermal/result.json')['exit_code'] == 0
assert p['same_binary'] and p['same_executable_path']
assert p['control_binary_sha256'] == p['candidate_binary_sha256']
assert len(p['depths']) == 128 and p['depths'][-1] == 262144
reference = read(H / 'reference-frontiers.json')
assert not reference['timings_reused'] and len(reference['points']) == 128
current_path = R / 'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'
current = read(current_path)
active = current['active_runtime']
assert active['label'] == p['label'] and active['plan_sha256'] == want
assert current['latest_release']['label'] == p['predecessor']['label']
assert active['admission']['preflight_exits'] == {'qwen-control': 0, 'qwen-candidate': 0}
result = dict(schema='lie.qwen.output-q8-address.model256k-method.v1',
    method_preparation_passed=True, actual_model_comparison_complete=False,
    original_model_performance_result_available=False, actual_window_in_progress_at_record=True,
    label=p['label'], plan_sha256=want, admission=active['admission'],
    tool_handle=active['local_driver_exec_session'],
    local_launcher_PID=active['local_launcher_PID'],
    local_launcher_start_ticks=active['local_launcher_start_ticks'],
    completed_cases_at_record=active.get('completed_cases', []),
    case_specs=p['case_specs'], case_seconds=p['case_seconds'], whole_seconds=p['whole_seconds'],
    CPU_limit_C=100, GPU_target='gfx1151', PP=2048, chunk=2048, TG=128, C=1,
    depths=p['depths'], diagnostic_profile_context=262144, diagnostic_profile_TG=1,
    same_binary=True, same_executable_path=True, binary_sha256=p['control_binary_sha256'],
    changed_environment='LIE_DIAG_OUTPUT_Q8_BUFFER=0/1', MTP=False,
    cache='RAM0/liveOFF/SSD0; unchanged temporary core snapshot policy',
    method_refusals=206, invalid_fresh_states_rejected=21,
    unchanged_ownership_helpers_and_main=24, actual_child_exit7_preserved=True,
    synthetic_CPU_full_frontier_oracle_checked=True, synthetic_protocol_is_not_GPU_evidence=True,
    full_numerical_lineage='R598; exact R599 object and R600 same-binary8K selected-kernel/output gates',
    new_binary_or_kernel_compilation=False, source_sha256=p['source_sha256'],
    frozen_method_source_sha256=p['analysis_source_sha256'],
    original_full_reference_IDs=reference, historical_timings_reused=False,
    predecessor=p['predecessor'], fresh_live=read(H/'freeze-live.json'),
    no_model_payload_hash=True, no_model_mutation=True, no_new_precision_narrowing=True,
    owned_closure_release_external_and_exact_CPU_replay_required=True,
    leases=[], lease_policy='owner-waived-five-fds', ports=[], future_grant=False,
    normal_selected='R584', normal_default_changed=False, MTP_optimization_paused=True,
    goal_complete=False)
save(H / 'method-result.json', result)
receipt = R / 'docs/development/validation/qwen-output-q8-address-model256k-method-2026-10-30.json'
save(receipt, result)
current['r601']['method_receipt'] = str(receipt.relative_to(R))
current['r601']['method_receipt_sha256'] = sha(receipt)
for name in ['latest_completed_block', 'last_completed_block']:
    current[name] = 'R601full256K method/206CPUrefusals/21fresh gates and live admission complete;actual full comparison running,results pending'
for name in ['next', 'next_action', 'next_available_safe_action', 'current_work']:
    current[name] = 'Observe the exact live R601 driver/session19566 and own keeper;finish two profiles/two full warmups/four128frontierABBA curves,then collect/replay/retire and decide using all samples. No second GPU scope.'
save(current_path, current)
inventory = []
for path in sorted(H.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts or path.suffix in ['.hsaco', '.o', '.gz', '.zst', '.pyc']:
        continue
    if path.name.startswith((p['label'], 'actual-window-')) or path.name == 'retained-method-inventory.json':
        continue  # The live driver owns these mutable logs until terminal.
    if path.stat().st_size > 250000:
        continue
    payload = path.read_bytes()
    retained = path
    if payload.endswith(b'\n\n') or any(line.rstrip(b'\r\n').endswith((b' ', b'\t')) for line in payload.splitlines(keepends=True)):
        retained = path.with_name(path.name + '.raw.json')
        save(retained, dict(original=str(path.relative_to(H)), sha256=sha(path), bytes=len(payload),
             encoding='base64', data=base64.b64encode(payload).decode('ascii')))
    inventory.append(dict(original=str(path.relative_to(H)), sha256=sha(path),
                          retained=str(retained.relative_to(H)), retained_sha256=sha(retained)))
save(H / 'retained-method-inventory.json', dict(files=inventory,
    frozen_scope_unchanged=True, live_driver_logs_excluded_until_terminal=True,
    performance_result_available=False, qualified_large_payloads_retained_locally=True))
print(json.dumps(dict(method_passed=True, actual_comparison_complete=False,
    recorded_case=active['current_case'], tool_handle=19566, selected='R584', receipt=str(receipt.relative_to(R)))))
