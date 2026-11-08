# SPDX-License-Identifier: MIT
"""Bind a later partial snapshot without changing the original observer."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[1]
read = lambda p: json.loads(p.read_bytes())


def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path.relative_to(R)), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    path = H / 'active-repetition-boundary-20261108T042157622217Z.json'
    row = read(path)
    assert row['actual_exit_code'] == 0 and row['read_only'] is True
    assert row['audit_source_sha256'] == pin(R / 'tools/qualification/mini_trajectory_audit.py')['sha256']
    assert row['boundary_module_sha256'] == pin(R / 'tools/qualification/mini_trajectory_boundary.py')['sha256']
    assert row['observer_source_sha256'] == pin(H / 'inspect-repetition-boundary.py')['sha256']
    assert row['base_observer_sha256'] == pin(H / 'inspect-active-task.py')['sha256']
    observed = row['observation']
    assert observed == json.loads(row['stdout'])
    assert observed['plan_sha256'] == pin(H / 'window-plan.json')['sha256']
    trajectory = observed['trajectory']
    summary, runs = trajectory['summary'], trajectory['runs']
    assert summary['agent_steps'] == 383 and summary['zero_usage_agent_steps'] == 0
    assert runs['actions']['consecutive'] == 360 and runs['actions']['reaches_snapshot_end']
    assert runs['actions']['first']['agent_index_zero_based'] == 23
    assert runs['actions']['last']['agent_index_zero_based'] == 382
    assert runs['actions']['prompt_usage']['strictly_increasing_steps'] == 359
    assert runs['actions_and_feedback']['consecutive'] == 293
    assert runs['full_roundtrip']['consecutive'] == 284
    assert not runs['actions_and_feedback']['reaches_snapshot_end']
    assert not runs['full_roundtrip']['reaches_snapshot_end']
    assert runs['actions_and_feedback']['last']['agent_index_zero_based'] == 315
    assert runs['full_roundtrip']['last']['agent_index_zero_based'] == 315
    diagnostics = observed['context_telemetry']['diagnostics']
    cache = observed['context_telemetry']['cache']
    last = runs['actions']['last']
    assert last['prompt_tokens_accounted'] == 207223
    assert last['completion_tokens_accounted'] == 418
    assert diagnostics['last_prefill_cached'] == diagnostics['last_prefill_context'] == 207101
    assert diagnostics['last_prefill_context'] + diagnostics['last_prefill_tokens'] == last['prompt_tokens_accounted']
    assert last['prompt_tokens_accounted'] + last['completion_tokens_accounted'] == cache['observed_tokens'] == 207641
    assert cache['observed_tokens'] < cache['context_tokens'] == 262144
    assert cache['desired_bytes'] == 21621148653 and cache['entries'] == 3
    deltas = observed['task_counter_deltas']
    assert deltas['scheduler']['completed'] == deltas['completions']['retired_jobs'] == 383
    assert all(v == 0 for k, v in deltas['scheduler'].items() if k != 'completed')
    assert all(v == 0 for k, v in deltas['completions'].items() if k != 'retired_jobs')
    assert all(v == 0 for v in deltas['token_loops'].values())
    thermal_path = H / 'repetition-context-followup-thermal/result.json'
    thermal = read(thermal_path)
    assert thermal['child_exit_code'] == thermal['exit_code'] == 0 and thermal['reason'] is None
    out = dict(passed=True, source=pin(Path(__file__)), observation=pin(path),
        thermal=pin(thermal_path), observed_at=observed['observed_at'], task=observed['task'],
        agent_steps=383, consecutive_same_actions=360,
        maximum_same_actions_and_feedback=293, maximum_full_roundtrip=284,
        actions_repeat_through_snapshot_end=True, feedback_not_identical_through_snapshot_end=True,
        accounted_prompt_tokens=207223, accounted_answer_tokens=418,
        reported_cached_context_tokens=207101, reported_new_suffix_tokens=122,
        reported_observed_tokens=207641, context_capacity=262144,
        reported_cache_budget_bytes=21621148653,
        repeated_actions_begin_at_prompt_tokens=12406,
        native_calls_continue_to_retire=True, physical_KV_contents_proven=False,
        source_or_harness_changed=False, task_verdict_inferred=False,
        new_model_request=False, new_GPU_window=False, root_cause_isolated=False,
        snapshot_reads_are_atomic=False, new_performance_measurement=False, future_grant=False)
    (H / 'repetition-followup-qualification.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(passed=True, agent_steps=383, same_actions=360,
        same_feedback_through_end=False, reported_observed_tokens=207641,
        task_verdict_inferred=False, root_cause_isolated=False)), flush=True)


if __name__ == '__main__':
    main()
