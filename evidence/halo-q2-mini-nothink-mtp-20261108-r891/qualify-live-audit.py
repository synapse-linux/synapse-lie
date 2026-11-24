# SPDX-License-Identifier: MIT
"""Bind CPU controls, saved native replay and partial live repetition evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path


H = Path(__file__).resolve().parent
R = H.parents[1]
MODULE = R / 'tools/qualification/mini_trajectory_audit.py'
TEST = R / 'tools/qualification/test-mini-trajectory-audit.py'
read = lambda p: json.loads(p.read_bytes())


def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path.relative_to(R)), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    spec = importlib.util.spec_from_file_location('native_audit', MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    thermal = read(H / 'live-roundtrip-controls-thermal/result.json')
    assert thermal['child_exit_code'] == thermal['exit_code'] == 0
    assert thermal['reason'] is None and max(thermal['peak_c'].values()) < 98
    log = (H / 'live-roundtrip-controls-thermal/command.log').read_text()
    assert '\nRan 5 tests in ' in log and '\nOK\n' in log
    historical = R / 'evidence/halo-q2-mini-nothink-mtp-20261107-r871'
    plan = read(historical / 'window-plan.json')
    root = historical / plan['label']
    strong = read(root / 'strong-closure.json')
    verified = read(historical / 'collection-verification.json')
    assert pin(root / 'strong-closure.json')['sha256'] == verified['strong_sha256']
    replay = []
    for task, agent_steps, zero_usage in [('break-filter-js-from-html', 13, 0),
                                         ('fix-ocaml-gc', 1193, 895)]:
        job = next(row for row in plan['evaluation']['jobs'] if row['task'] == task)
        path = next((root / 'q2/benchmark/jobs' / job['job_name']).glob('*/agent/trajectory.json'))
        source = pin(path)
        assert source['sha256'] == strong['artifact_hashes'][str(path.relative_to(root))]
        counts = module.summarize(read(path))
        assert counts['agent_steps'] == agent_steps and counts['zero_usage_agent_steps'] == zero_usage
        replay.append(dict(task=task, source=source, counts=counts, new_task=False))
    paths = [H / 'active-task-audit-20261108T031934455264Z.json',
             H / 'active-task-audit-20261108T032151062210Z.json']
    records = [read(path) for path in paths]
    for row in records:
        assert row['actual_exit_code'] == 0 and row['read_only'] is True
        assert row['observer_source_sha256'] == pin(H / 'inspect-active-task.py')['sha256']
        observed = row['observation']
        assert json.loads(row['stdout']) == observed
        assert observed['plan_sha256'] == pin(H / 'window-plan.json')['sha256']
        assert observed['task'] == 'break-filter-js-from-html'
        assert observed['new_task'] is observed['new_model_request'] is observed['original_harness_modified'] is False
    assert records[0]['audit_source_sha256'] == pin(H / 'mini-trajectory-audit-initial.py')['sha256']
    current = records[-1]
    assert current['audit_source_sha256'] == pin(MODULE)['sha256']
    observed = current['observation']
    counts = observed['trajectory']
    assert counts['agent_steps'] == 159 and counts['zero_usage_agent_steps'] == 0
    assert counts['exact_turn_action_lists']['longest_consecutive'] == 136
    assert counts['exact_observation_content_lists']['longest_consecutive'] == 136
    assert counts['exact_message_action_observation_roundtrips']['longest_consecutive'] == 127
    assert counts['steps_with_observations'] == 159
    deltas = observed['task_counter_deltas']
    assert deltas['scheduler']['failed'] == deltas['scheduler']['output_validation_errors'] == 0
    assert deltas['scheduler']['reasoning_tokens'] == 0
    assert all(value == 0 for value in deltas['token_loops'].values())
    assert all(deltas['completions'][key] == 0 for key in
               ('empty_open', 'empty_closed', 'empty_no_reasoning', 'whitespace_only'))
    record = dict(passed=True, audit_controls=5,
        source_pins=[pin(MODULE), pin(TEST), pin(H / 'inspect-active-task.py'), pin(Path(__file__))],
        live_observation_pins=[pin(path) for path in paths],
        thermal=pin(H / 'live-roundtrip-controls-thermal/result.json'),
        original_Mini_plan_sha256=observed['plan_sha256'], partial_observed_at=observed['observed_at'],
        task=observed['task'], finding='AGENT_ROUNDTRIP_REPETITION_WITH_ZERO_RECORDED_CORE_ERRORS',
        historical_original_trajectory_replays=replay,
        current_partial_counts=counts, current_task_counter_deltas=deltas,
        root_cause_isolated=False, completed_task_verdict=False, quality_promotion=False,
        original_harness_modified=False, model_source_or_settings_changed=False,
        original_task_stopped=False, original_task_retried=False, new_GPU_window=False,
        new_model_request=False, new_performance_measurement=False, future_grant=False,
        limitations=['Exact repeated actions and content do not identify a kernel, MTP, cache or model cause',
                     'Trajectory and telemetry are consecutive live reads, not an atomic snapshot',
                     'Observed text-marker counts are not counts of distinct exceptions',
                     'Zero per-request token repetition episodes does not exclude repeated agent turns',
                     'No raw task commands, responses or token-ID values are exported'])
    (H / 'live-audit-qualification.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(passed=True, audit_controls=5,
        original_trajectory_replays=len(replay), repeated_actions_and_feedback=136,
        repeated_full_roundtrips=127, root_cause_isolated=False, new_GPU_window=False)), flush=True)


if __name__ == '__main__':
    main()
