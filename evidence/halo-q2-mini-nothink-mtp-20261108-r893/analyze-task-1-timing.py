# SPDX-License-Identifier: MIT
"""Close retained native and owner ledgers separately; never invent a latency cause."""
import datetime
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parents[1]
W=R/'evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886/workspace'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def nanoseconds(start,end):
    first,last=map(datetime.datetime.fromisoformat,(start,end))
    delta=last-first
    assert delta.days>=0
    return (delta.days*86400+delta.seconds)*1000000000+delta.microseconds*1000


def integer(value):
    assert type(value)is int and 0<=value<2**64
    return value


def delta(before,after):
    a,b=integer(before),integer(after);assert b>=a
    return b-a


def main():
    path=H/'completed-task-1-phase-timing-qualified-audit.json'
    record=read(path);assert record['actual_exit_code']==0
    assert record['source_sha256']==sha(H/'inspect-completed-task-1-phase-timing-qualified.py')
    observed=record['observation'];reference=read(H/'completed-task-1-audit.json')['observation']
    for key in ('native_result_sha256','task_audit_sha256','before_sha256','after_sha256','canonical_phase_deltas'):
        assert observed[key]==reference[key],key
    assert observed['native_passed']is True and observed['original_reward']=={'reward':1.0}
    before,after=[observed['timing_snapshots'][k]for k in('before','after')]
    for snapshot in (before,after):
        assert all(snapshot['flags'][k]is True for k in('enabled','valid','host_cpu_valid'))
    counters={k:delta(v,after['counters'][k])for k,v in before['counters'].items()}
    service={phase:{k:delta(before['service'][phase][k],after['service'][phase][k])
        for k in('calls','tokens','duration_ns','failed_calls')}for phase in('prefill','decode','restore','capture')}
    for phase in service:assert service[phase]['failed_calls']==0
    owner=counters['owner_ns']
    service_ns=sum(v['duration_ns']for v in service.values())
    residual=owner-service_ns-counters['owner_other_ns']
    assert residual==0,'Owner partition does not close; no attribution claim'
    for phase in ('prefill','decode'):
        for key in ('calls','tokens','failed_calls'):
            assert service[phase][key]==observed['canonical_phase_deltas'][phase][key]
    native_ns=nanoseconds(observed['original_started_at'],observed['original_finished_at'])
    phases={}
    last=datetime.datetime.fromisoformat(observed['original_started_at'])
    for name in ('environment_setup','agent_setup','agent_execution','verifier'):
        phase=observed['native_timestamp_phases'][name];assert phase['available']is True
        first,end=map(datetime.datetime.fromisoformat,(phase['started_at'],phase['finished_at']))
        assert first>=last and end>=first
        phases[name]=nanoseconds(phase['started_at'],phase['finished_at'])
        assert phases[name]/1e9==phase['seconds']
        last=end
    assert last<=datetime.datetime.fromisoformat(observed['original_finished_at'])
    native_unclassified=native_ns-sum(phases.values());assert native_unclassified>=0
    receipt=read(W/'build/build-receipt.json')
    sources={}
    for name in ('src/diagnostics.c','src/core_owner_wait.c','include/lie/diagnostics.h','src/http/telemetry.c'):
        assert sha(W/name)==receipt['source_sha256'][name]
        sources[name]=sha(W/name)
    result=dict(passed=True,scope='Two distinct retained timing ledgers, not GPU event profiling or a matched throughput benchmark',
        source_sha256=sha(Path(__file__)),input_sha256=sha(path),
        initial_report_unit_label_correction=dict(path='task-1-timing-budget-initial.json',sha256=sha(H/'task-1-timing-budget-initial.json'),note='Initial report grouped owner_cpu_turns under CPU_ns; current report separates the count from nanoseconds'),qualified_R886_source_sha256=sources,
        native_task_wall_ns=native_ns,native_nonoverlapping_phases_ns=phases,
        native_unclassified_setup_gaps_teardown_ns=native_unclassified,
        native_phase_partition_residual_ns=native_ns-sum(phases.values())-native_unclassified,
        completed_owner_wall_ns=owner,owner_service=service,owner_other_ns=counters['owner_other_ns'],
        owner_partition_residual_ns=residual,
        canonical_model_phase_ns={p:observed['canonical_phase_deltas'][p]['duration_ns']for p in('prefill','decode')},
        prefill_timer_scope_difference_ns=observed['canonical_phase_deltas']['prefill']['duration_ns']-service['prefill']['duration_ns'],
        completed_owner_poll_ns={p:counters[p]for p in('poll_active_ns','poll_idle_ns')},
        owner_thread_CPU_ns={k:v for k,v in counters.items()if 'cpu_'in k and k.endswith('_ns')},
        owner_CPU_turns=counters['owner_cpu_turns'],
        restore_calls=service['restore']['calls'],cache_captures=delta(before['cache']['captures'],after['cache']['captures']),
        cache_hits=delta(before['cache']['hits'],after['cache']['hits']),cache_misses=delta(before['cache']['misses'],after['cache']['misses']),
        SSD_enabled=after['SSD']['enabled'],SSD_read_ns=delta(before['SSD']['read_ns'],after['SSD']['read_ns']),
        SSD_write_ns=delta(before['SSD']['write_ns'],after['SSD']['write_ns']),
        completed_preparation_wait_ns=delta(before['preparation']['observed_wait_ns'],after['preparation']['observed_wait_ns']),
        unimplemented_latency_placeholder_nonnull=before['unimplemented_latency_placeholder_nonnull']or after['unimplemented_latency_placeholder_nonnull'],
        cross_layer_HTTP_request_latency_measured=False,
        placeholder_scope_correction='The old observer called this request_latency_recorded; src/http/telemetry.c emits hard-coded null for the unknown latency block. No request timing is inferred from it.',
        limits=['Native task timestamps and before/after core snapshots are different outer windows',
            'Ongoing polls are not yet charged; poll durations do not partition native task wall',
            'Owner other wall can include provider work; it is not pure scheduler cost',
            'Thread CPU and selected call-site CPU counters overlap wall/provider work; do not add them',
            'Preparation waits and decode gaps may overlap other work; do not add them',
            'The latency top-level block is unimplemented hard-coded null; it is not a per-request latency measurement',
            'Outside completed owner wall is not automatically outside LIE HTTP or attributed to Harbor',
            'Canonical and diagnostic prefill clocks differ here by26231229ns; do not interchange them'],
        active_harness_changed=False,new_model_request=False,new_GPU_work=False,primary_slowdown_cause_identified=False,
        existing_native_task_verdict_changed=False,future_grant=False)
    with(H/'task-1-timing-budget.json').open('x')as target:json.dump(result,target,indent=2);target.write('\n')
    print(json.dumps(dict(passed=True,native_task_seconds=native_ns/1e9,native_phases_seconds={k:v/1e9 for k,v in phases.items()},
        native_other_seconds=native_unclassified/1e9,owner_seconds=owner/1e9,owner_partition_residual_ns=residual,
        cache_seconds=(service['restore']['duration_ns']+service['capture']['duration_ns'])/1e9,
        HTTP_request_latency_measured=result['cross_layer_HTTP_request_latency_measured'],primary_cause_identified=False)))


if __name__=='__main__':main()
