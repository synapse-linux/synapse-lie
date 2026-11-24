# SPDX-License-Identifier: MIT
"""Bind the observed history frontier and a separate host-build follow-up."""
import hashlib
import json
from pathlib import Path


H = Path(__file__).resolve().parent
R = H.parents[1]
E = R / 'evidence/q2-ar-prefill-recovery-20261019'
W = E / ('r886-q8-weight-hint-normal-build-retry/'
         'lie-q8-weight-hint-normal-build-20261108-r886/workspace')
read = lambda p: json.loads(p.read_bytes())


def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path.relative_to(R)), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    path = H / 'active-repetition-boundary-20261108T033614518349Z.json'
    record = read(path)
    assert record['actual_exit_code'] == 0 and record['read_only'] is True
    assert record['boundary_module_sha256'] == pin(R / 'tools/qualification/mini_trajectory_boundary.py')['sha256']
    assert record['base_observer_sha256'] == pin(H / 'inspect-active-task.py')['sha256']
    assert record['observer_source_sha256'] == pin(H / 'inspect-repetition-boundary.py')['sha256']
    observed = record['observation']
    assert observed == json.loads(record['stdout'])
    assert observed['plan_sha256'] == pin(H / 'window-plan.json')['sha256']
    runs = observed['trajectory']['runs']
    pair, complete = runs['actions_and_feedback'], runs['full_roundtrip']
    assert pair['consecutive'] == 191 and pair['first']['agent_index_zero_based'] == 23
    assert pair['first']['prompt_tokens_accounted'] == 12406
    assert complete['consecutive'] == 182 and complete['first']['agent_index_zero_based'] == 32
    assert pair['prompt_usage']['strictly_increasing_steps'] == pair['consecutive'] - 1
    assert pair['prompt_usage']['equal_steps'] == pair['prompt_usage']['decreasing_steps'] == 0
    d = observed['context_telemetry']['diagnostics']
    cache = observed['context_telemetry']['cache']
    last = pair['last']
    prompt, output = last['prompt_tokens_accounted'], last['completion_tokens_accounted']
    assert prompt == 114991 and output == 418
    assert d['last_prefill_context'] == d['last_prefill_cached'] == prompt + output == 115409
    assert d['last_prefill_context'] + d['last_prefill_tokens'] == cache['observed_tokens'] == 115531
    assert 0 < cache['observed_tokens'] < cache['context_tokens'] == 262144
    thermal = read(H / 'repetition-boundary-controls-thermal/result.json')
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0 and thermal['reason'] is None
    assert '\nRan 3 tests in ' in (H / 'repetition-boundary-controls-thermal/command.log').read_text()
    build = W / 'build/build-receipt.json'
    assert pin(build)['sha256'] == read(E / 'r888-q8-normal-delivery-model256k/window-plan.json')['build_proof_sha256']
    receipt = read(build)
    assert receipt['binaries']['server']['sha256'] == read(H / 'window-plan.json')['server_sha256']
    a = receipt['actual_adapter_compile_command']['argv']
    executor = receipt['actual_executor_compile_command']['argv']
    assert not [arg for arg in a if arg.startswith('-O')]
    assert [arg for arg in executor if arg.startswith('-O')] == ['-O2', '-O2']
    out = dict(passed=True, source=pin(Path(__file__)), observation=pin(path),
        boundary_module=pin(R / 'tools/qualification/mini_trajectory_boundary.py'),
        boundary_tests=pin(R / 'tools/qualification/test-mini-trajectory-boundary.py'),
        boundary_controls=3, controls_result=pin(H / 'repetition-boundary-controls-thermal/result.json'),
        observed_at=observed['observed_at'], original_run=observed['label'], task=observed['task'],
        repeated_actions_and_feedback=pair, repeated_complete_roundtrips=complete,
        current_frontier=dict(previous_prompt_tokens=prompt, previous_output_tokens=output,
            reported_context_tokens=d['last_prefill_context'], reported_cached_tokens=d['last_prefill_cached'],
            new_suffix_tokens=d['last_prefill_tokens'], reported_observed_tokens=cache['observed_tokens'],
            context_capacity=cache['context_tokens'], reported_frontier_arithmetic_matches=True),
        interpretation=dict(history_accounting_grows_each_repeated_turn=True,
            repeat_begins_before_context_capacity=True, overflow_explains_observed_start=False,
            physical_KV_state_contents_proven=False, model_MTP_or_cache_cause_isolated=False,
            consecutive_live_reads_not_atomic=True),
        host_build_follow_up=dict(build_receipt=pin(build),
            adapter_explicit_optimization_arguments=[], executor_explicit_optimization_arguments=['-O2','-O2'],
            source_adapter=CANDIDATE_ADAPTER,
            public_Release_driver=pin(R / 'cmake/BuildTarget.cmake'),
            observation='Qualified adapter command replays the historical recipe without explicit -O arguments; the public product driver requests Release',
            hypothesis='Check effective adapter compiler mode, then compare an explicitly optimized host-only adapter with unchanged assertions, feature macros, numerical objects, protocol and model',
            effect_measured=False, R888_prefill_delta_cause_proven=False, prototype_built=False,
            numerical_or_default_source_changed=False, device_scope_admitted=False),
        root_cause_isolated=False, task_verdict_inferred=False, original_task_modified=False,
        original_task_stopped=False, new_model_request=False, new_GPU_window=False,
        new_performance_measurement=False, future_grant=False)
    (H / 'repetition-boundary-qualification.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(passed=True, boundary_controls=3,
        repeat_start_agent_index=23, start_prompt_tokens=12406, current_prompt_tokens=prompt,
        reported_frontier_matches=True, physical_KV_state_proven=False,
        host_adapter_optimization_hypothesis_only=True, new_GPU_window=False)), flush=True)


CANDIDATE_ADAPTER = 'adapters/gufo.cpp through the actual R886 recorded compile command'
if __name__ == '__main__':
    main()
