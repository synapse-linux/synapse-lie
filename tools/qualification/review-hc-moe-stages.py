#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Full HC outputs plus calibrated, nonadditive wave issued-work intervals."""
import importlib.util
import json
import math
import statistics
import struct
from pathlib import Path

def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(filename))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

parent=load('hc_stage_arrays','review-hc-moe-register-even.py')
clock=load('hc_stage_clock','review-ssm-stages.py')
GUARD=16
MARKS=6
CAPACITY=2049*8*MARKS
POISON=(1<<64)-1
PHASES=('expert_prepare','residual_norm_partials','scale_half_publish',
        'next_injection_dots','final_fold_issue')

def protocol(records):
    cases,timing=parent.protocol(records,timing_field='instrumented')
    expected=[dict(graph_binding=v,argument_values_checked=16,
        pointer_values_checked=11,grid=[2048,1,1],block=[256,1,1],
        gate_stride=513,used=10,parts=3,hidden=2560,eps_bits=897988541,
        in_place_next=True,distinct_function=True)for v in range(2)]
    assert [r for r in records if 'graph_binding' in r]==expected,'Original graph prefix'
    expected=[dict(stage_graph_binding=v,original_arguments_checked=16,
        total_arguments_checked=17 if v else 16,stamp_pointer_checked=bool(v))for v in range(2)]
    bindings=[r for r in records if 'stage_graph_binding' in r]
    assert bindings==expected,'Stage graph argument'
    assert all(type(row['stamp_pointer_checked'])is bool and all(type(row[k])is int
        for k in ('stage_graph_binding','original_arguments_checked','total_arguments_checked'))
        for row in bindings),'Stage graph field types'
    return cases,timing

def identity_check(meta):
    assert len(meta)==1,'Unexpected timer metadata records'
    row=meta[0];rate=row.get('wall_clock_khz')
    assert type(rate) is int and rate>0,'Invalid wall-clock rate'
    assert row==dict(schema='lie.hc-moe-stage-samples.v1',wall_clock_khz=rate,
        capacity_words=CAPACITY,guard_words=GUARD,marks_per_wave=MARKS,
        timer='wall_clock64',store_completion_sampled=False),'Timer identity'
    return rate

def sample_check(values,rows,rate,event_ms=None):
    assert type(rows) is int and 16<=rows<=2049,'Invalid marker geometry'
    assert type(rate) is int and rate>0,'Invalid marker rate'
    assert len(values)==CAPACITY+2*GUARD,'Incomplete timestamp span'
    active=rows*8*MARKS
    assert all(type(v) is int and 0<=v<=POISON for v in values),'Invalid timestamp type'
    assert all(v==POISON for v in values[:GUARD]+values[GUARD+active:]),'Stamp guard/tail write'
    waves=[values[i:i+MARKS]for i in range(GUARD,GUARD+active,MARKS)]
    assert all(0<w[0]<w[-1]<POISON and all(a<=b for a,b in zip(w,w[1:]))for w in waves),'Missing/unordered marks'
    span=(max(w[-1]for w in waves)-min(w[0]for w in waves))/rate
    assert math.isfinite(span) and span>0,'Invalid marker span'
    if event_ms is not None:
        assert type(event_ms) in (int,float) and math.isfinite(event_ms) and event_ms>0,'Invalid enclosing event'
        # Last of two complete calls: necessary containment, not clock calibration.
        assert span<=event_ms*1.02+.01,'Markers exceed enclosing event'
    def describe(ticks):
        ordered=sorted(t/rate for t in ticks)
        return dict(min=ordered[0],median=statistics.median(ordered),
            p95=ordered[math.ceil(len(ordered)*.95)-1],max=ordered[-1],
            zero_tick_intervals=ticks.count(0))
    phases={};by_wave={}
    for i,phase in enumerate(PHASES):
        ticks=[w[i+1]-w[i]for w in waves]
        phases[phase]=describe(ticks)
    for wave in range(8):
        by_wave[str(wave)]={phase:describe([w[i+1]-w[i]for w in waves[wave::8]])
            for i,phase in enumerate(PHASES)}
    # No sum over waves or medians: they overlap and have different residency.
    return dict(waves=len(waves),phases_ms=phases,per_wave_phases_ms=by_wave,
        final_fold_work_wave=0,clock_tick_ms=1/rate,
        all_wave_marker_span_ms=span,additive_latency=False,
        store_completion_included=False)

def sample_cases():
    # Numeric rows2048 precede changed-input graphs and eight ABBA rounds;
    # the final numeric rows2049 case follows them, matching the actual fixture.
    cases=[(0,i*2+passno,n)for i,n in enumerate(parent.numeric.ROWS[:8])for passno in range(2)]
    cases += [(1,i,2048)for i in range(6)]
    cases += [(2,i,2048)for i in range(8)]
    cases += [(0,16+passno,2049)for passno in range(2)]
    return cases

def read_samples(stream,rate,timing_records):
    timing={r['timing_round']:r['milliseconds']for r in timing_records if
            'timing_round'in r and r.get('instrumented') is True}
    assert set(timing)==set(range(8)),'Missing instrumented events'
    result=[]
    for kind,index,rows in sample_cases():
        header=stream.read(32)
        assert len(header)==32,'Missing marker header'
        assert struct.unpack('<4Q',header)==(kind,index,rows,CAPACITY+2*GUARD),'Marker identity/order'
        data=stream.read((CAPACITY+2*GUARD)*8)
        assert len(data)==(CAPACITY+2*GUARD)*8,'Truncated marker body'
        values=list(struct.unpack('<'+str(CAPACITY+2*GUARD)+'Q',data))
        result.append(dict(kind=kind,index=index,rows=rows,
            **sample_check(values,rows,rate,timing[index]if kind==2 else None)))
    assert stream.read(1)==b'','Trailing marker bytes'
    return result

def perturbation_check(timing):
    native=timing['samples_ms']['native'];instrumented=timing['samples_ms']['candidate']
    assert len(native)==len(instrumented)==6,'Missing complete-operator pairs'
    normalized=dict(pairs=[dict(native_ms=1,candidate_ms=1)]*2+[
        dict(native_ms=a,candidate_ms=b)for a,b in zip(native,instrumented)],
        latency_delta_pct=timing['latency_change_percent'])
    # Original instrument-admissibility policy, including both negative and
    # positive perturbation. It is not a minimum product-improvement threshold.
    return clock.perturbation_check(normalized)

def check(root,sha):
    root=Path(root)
    plan=json.loads((root/'plan.json').read_text())
    assert plan['schema']=='synapse-lie.hc-moe-stages-component.v1'
    base=parent.check(root,sha,protocol_reader=protocol,
        scope='Selected HC MoE register-even and private issued-work instrumentation')
    rate=identity_check([json.loads(x)for x in (root/'arrays.bin.gz.stages.jsonl').read_text().splitlines()])
    calibration=clock.calibration_check([json.loads(x)for x in (root/'arrays.bin.gz.clock.jsonl').read_text().splitlines()],rate)
    records=[json.loads(x)for x in (root/'fixture.jsonl').read_text().splitlines()]
    with (root/'arrays.bin.gz.stages.bin').open('rb')as stream:
        stages=read_samples(stream,rate,records)
    perturbation=perturbation_check(base)
    # Strip optimization labels; these are instrumented/control durations.
    instrumentation={k:base.pop(k)for k in ('samples_ms','means_ms','latency_change_percent',
                                            'paired_change_percent','favorable_pairs','discarded_samples')}
    instrumentation.pop('favorable_pairs')
    return dict(**base,wall_clock_khz=rate,stage_records=stages,
        instrumentation=instrumentation,performance_assessed=False,
        resource_cause_qualified=False,timer_calibration=calibration,
        perturbation=perturbation,
        stage_intervals_qualified=calibration['qualified']and perturbation['qualified'],
        interpretation='Overlapping wave issued-work intervals, not additive kernel/model costs, durable-store completion, bandwidth or stall attribution.')
