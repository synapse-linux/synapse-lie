# SPDX-License-Identifier: MIT
"""Bind the original Mini's capacity transition and public recovery categories."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[1]
read = lambda p: json.loads(p.read_bytes())


def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path.relative_to(R)), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def observed(name, observer):
    path = H / name
    record = read(path)
    assert record['actual_exit_code'] == 0 and record['read_only'] is True
    assert record['observer_source_sha256'] == pin(H / observer)['sha256']
    data = record['observation']
    assert data['plan_sha256'] == pin(H / 'window-plan.json')['sha256']
    if 'stdout' in record:
        assert data == json.loads(record['stdout'])
    return data, pin(path)


def main():
    before, before_pin = observed('active-repetition-boundary-20261108T044651829678Z.json', 'inspect-repetition-boundary.py')
    full, full_pin = observed('active-repetition-boundary-20261108T045057569590Z.json', 'inspect-repetition-boundary.py')
    recovery, recovery_pin = observed('active-context-recovery-errors-20261108T045747680469Z.json', 'inspect-context-recovery-logs.py')
    for row in (before, full, recovery):
        deltas = row['task_counter_deltas']
        assert deltas['scheduler']['completed'] + deltas['scheduler']['failed'] == deltas['completions']['retired_jobs']
        assert deltas['scheduler']['cancelled'] == deltas['scheduler']['output_validation_errors'] == 0
    assert before['context_telemetry']['cache']['observed_tokens'] == 257159
    assert before['task_counter_deltas']['scheduler']['failed'] == 0
    assert full['context_telemetry']['cache']['observed_tokens'] == full['context_telemetry']['cache']['context_tokens'] == 262144
    assert full['task_counter_deltas']['scheduler']['failed'] == 38
    assert full['trajectory']['summary']['agent_steps'] == recovery['trajectory']['agent_steps'] == 481
    assert full['trajectory']['runs']['actions']['consecutive'] == 458
    assert full['trajectory']['runs']['actions']['first']['prompt_tokens_accounted'] == 12406
    assert recovery['task_counter_deltas']['scheduler']['failed'] == 218
    assert recovery['task_counter_deltas']['scheduler']['completed'] == 554
    errors = recovery['capacity_errors']
    assert errors['prompt_budget_field_present'] is False
    assert errors['raw_log_content_exported'] is False
    assert errors['public_Harbor_source_sha256'] == read(H / 'window-plan.json')['harbor_original_sources']['agents/terminus_2/terminus_2.py']
    native = next(row for row in errors['logs'] if row['path'].endswith('/trial.log'))
    assert native['tail_start_offset'] == 0
    counts = native['marker_line_counts']
    assert [counts['public_Harbor_line_' + str(n)] for n in (1020, 1030, 1040, 1045, 1056)] == [73, 73, 73, 73, 72]
    assert all(counts['public_Harbor_line_' + str(n)] == 0 for n in (1017, 1038, 1058, 1062))
    public, public_pin = observed('original-context-recovery-handler-20261108T045905430988Z.json', 'inspect-context-recovery-handler.py')
    source = next(row for row in public['source_findings'] if row['source'] == 'agents/terminus_2/terminus_2.py')
    code = {row['line']: row['public_source'] for row in source['public_context_recovery_source']}
    assert 'target_free_tokens=4000' in code[1025]
    assert 'self._llm.call(' in code[1051] and 'await chat.chat(' in code[1071]
    assert 'Even fallback chat failed:' in code[1080]
    plan = read(H / 'window-plan.json')
    server_path = R / plan['local_inputs']['synapse-lie-server']
    server = server_path.read_bytes()
    assert hashlib.sha256(server).hexdigest() == plan['server_sha256']
    literals = {text: server.count(text.encode()) for text in (
        'context_budget_exceeded', 'context_length_exceeded',
        'Context length exceeded: request exceeds the available context ', 'prompt_budget')}
    assert literals['context_length_exceeded'] == 1 and literals['prompt_budget'] == 0
    thermal_paths = [H / name / 'result.json' for name in (
        'repetition-capacity-followup-thermal', 'repetition-capacity-transition-thermal',
        'capacity-error-categories-thermal', 'context-recovery-source-thermal',
        'context-recovery-log-categories-thermal', 'context-recovery-handler-source-thermal')]
    for path in thermal_paths:
        row = read(path)
        assert row['child_exit_code'] == row['exit_code'] == 0 and row['reason'] is None
        assert max(row['peak_c'].values()) < 98
    result = dict(passed=True, source=pin(Path(__file__)),
        before_capacity=before_pin, at_capacity=full_pin, native_recovery=recovery_pin,
        pinned_public_handler=public_pin, CPU_thermal=[pin(p) for p in thermal_paths],
        frozen_server=dict(path=str(server_path.relative_to(R)), bytes=len(server), sha256=plan['server_sha256']),
        server_literal_counts=literals, server_literals_are_not_function_launch_proof=True,
        native_log_marker_counts_are_not_distinct_model_failures=True,
        native_context_recovery_recognized=True, successful_main_agent_recovery_proven=False,
        short_summary_success_does_not_mean_task_success=True,
        original_actions_repeat_before_capacity=True, capacity_explains_initial_loop=False,
        physical_KV_correctness_proven=False, exact_rejected_request_token_budget_unavailable=True,
        new_model_request=False, new_GPU_window=False, original_harness_modified=False,
        task_verdict_inferred=False, original_task_stopped_or_retried=False,
        primary_loop_or_recovery_root_cause_isolated=False, future_grant=False)
    (H / 'capacity-recovery-qualification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, at_capacity_failed_jobs=38, later_failed_jobs=218,
        native_full_summary_failure_markers=73, native_short_summary_success_markers=72,
        original_agent_steps=481, effective_main_recovery_proven=False,
        root_cause_isolated=False, new_GPU_window=False)), flush=True)


if __name__ == '__main__':
    main()
