# SPDX-License-Identifier: MIT
"""Synthetic stage-marker review, not a stall, bandwidth or model-speed verdict."""
import importlib.util
import json
import math
import statistics
import struct
import sys
from pathlib import Path

spec=importlib.util.spec_from_file_location('ssm_arrays',Path(__file__).with_name('review-ssm-wave16.py'))
arrays=importlib.util.module_from_spec(spec);spec.loader.exec_module(arrays)
GUARD=16
CAPACITY=17*64*8*3
POISON=(1<<64)-1

def advance(seed,count):
    """Independent affine composition, unlike the GPU's iterative loop."""
    mask=(1<<32)-1;mul=1664525;add=1013904223
    while count:
        if count&1:seed=(mul*seed+add)&mask
        add=(add*(mul+1))&mask;mul=(mul*mul)&mask;count>>=1
    return seed

def calibration_check(records,rate):
    assert type(rate) is int and rate>0,'Invalid calibration rate'
    assert len(records)==17 and records[-1]==dict(clock_complete=True,cases=16,refusals=6),'Clock collection incomplete'
    samples=[]
    for index,row in enumerate(records[:-1]):
        round,position=divmod(index,2)
        iterations=1048576 if (round+position)%2 else 65536
        assert set(row)=={'round','position','iterations','warmup','event_ms','host_ns','values'},'Clock fields'
        assert all(type(row[k]) is int for k in ('round','position','iterations')),'Clock identity types'
        assert row['round']==round and row['position']==position and row['iterations']==iterations and row['warmup'] is (round<2),'Clock order'
        event=row['event_ms'];host=row['host_ns'];values=row['values']
        assert type(event) in (int,float) and math.isfinite(event) and event>0,'Clock event'
        assert type(host) is int and host>0 and event<=host/1e6*1.02+.01,'Host envelope'
        assert len(values)==128 and all(type(v) is int and 0<=v<=POISON for v in values),'Clock output span'
        assert all(v==POISON for v in values[:16]+values[112:]),'Clock guard'
        ticks=None
        for lane in range(32):
            a,b,value=values[16+lane*3:19+lane*3]
            assert 0<a<b<POISON,'Clock sample order'
            assert value==advance(0x12345000+lane,iterations),'Clock work/checksum'
            if ticks is None:ticks=(a,b)
            assert (a,b)==ticks,'One-wave clock coherence'
        elapsed=(ticks[1]-ticks[0])/rate
        assert elapsed<=event*1.02+.01,'Clock exceeds event envelope'
        samples.append(dict(round=round,iterations=iterations,warmup=round<2,
                            event_ms=event,wall_ms=elapsed))
    comparisons=[]
    for round in range(2,8):
        short,long=sorted(samples[round*2:round*2+2],key=lambda x:x['iterations'])
        event_delta=long['event_ms']-short['event_ms']
        wall_delta=long['wall_ms']-short['wall_ms']
        positive=event_delta>0 and wall_delta>0
        error=abs(wall_delta/event_delta-1) if positive else None
        comparisons.append(dict(round=round,event_delta_ms=event_delta,wall_delta_ms=wall_delta,
            relative_error=error,qualified=positive and error<=.10))
    return dict(qualified=all(x['qualified'] for x in comparisons),samples=samples,
        comparisons=comparisons,max_relative_error=.10,checksum_values_verified=512,
        method='Differences of long/short HIP events versus wall-clock intervals; host envelope checked.',
        scope='Target clock-rate consistency, not absolute physical-clock accuracy or a resource-cause verdict.')

def perturbation_check(timing):
    assert len(timing['pairs'])==8,'Missing perturbation pairs'
    deltas=[]
    for row in timing['pairs'][2:]:
        a=row['native_ms'];b=row['candidate_ms']
        assert math.isfinite(a) and math.isfinite(b) and a>0 and b>0
        deltas.append((b/a-1)*100)
    pairs=timing['pairs'][2:]
    delta=(sum(x['candidate_ms'] for x in pairs)/sum(x['native_ms'] for x in pairs)-1)*100
    assert math.isclose(delta,timing['latency_delta_pct'],rel_tol=1e-10,abs_tol=1e-10),'Perturbation summary mismatch'
    # These are instrument-admissibility bounds fixed before device execution,
    # not a minimum gain threshold for optimizing the product.
    return dict(qualified=abs(delta)<=5 and all(abs(d)<=10 for d in deltas),
        mean_delta_pct=delta,individual_delta_pct=deltas,
        max_abs_mean_delta_pct=5,max_abs_individual_delta_pct=10)

def identity_check(meta):
    assert len(meta)==1,'Unexpected timer metadata records'
    row=meta[0];rate=row.get('wall_clock_khz')
    assert type(rate) is int and rate>0,'Invalid wall-clock rate'
    assert row==dict(schema='lie.ssm-stage-samples.v1',wall_clock_khz=rate,
        capacity_words=CAPACITY,guard_words=GUARD,marks_per_wave=3,
        timer='wall_clock64',store_completion_sampled=False),'Timer identity'
    return rate

def sample_check(values,rows,rate,event_ms=None):
    assert len(values)==CAPACITY+2*GUARD,'Incomplete timestamp span'
    active=((rows+127)//128)*64*8*3
    assert active<=CAPACITY and active>0,'Invalid marker geometry'
    assert all(v==POISON for v in values[:GUARD]+values[GUARD+active:]),'Stamp guard/tail write'
    trips=[values[i:i+3] for i in range(GUARD,GUARD+active,3)]
    assert all(0<a<b<c<POISON for a,b,c in trips),'Missing/unordered marks'
    # kHz means ticks per millisecond. These are per-wave elapsed intervals,
    # not additive resource costs. Concurrent waves must never be summed.
    loop=[(b-a)/rate for a,b,c in trips]
    epilogue=[(c-b)/rate for a,b,c in trips]
    span=(max(t[2] for t in trips)-min(t[0] for t in trips))/rate
    assert all(math.isfinite(v) and v>0 for v in loop+epilogue+[span]),'Invalid time conversion'
    if event_ms is not None:
        assert math.isfinite(event_ms) and event_ms>0,'Invalid enclosing event'
        # Retained samples belong to the final of three operators inside this
        # event. This is a necessary bound, not an independent timer calibration.
        assert span<=event_ms*1.02+0.01,'Wall-clock samples exceed enclosing event'
    def describe(x):
        ordered=sorted(x)
        return dict(min=min(x),median=statistics.median(x),p95=ordered[math.ceil(len(x)*.95)-1],max=max(x))
    return dict(waves=len(trips),loop_issue_to_barrier_ms=describe(loop),
        epilogue_issue_ms=describe(epilogue),all_wave_marker_span_ms=span,
        additive_latency=False,store_completion_included=False)

def read_samples(stream,rate,timing):
    result=[]
    cases=[(0,i,n) for i,n in enumerate(arrays.ROWS)]+[(1,i,2048) for i in range(8)]
    for kind,index,rows in cases:
        header=stream.read(32)
        assert len(header)==32,'Missing marker header'
        assert struct.unpack('<4Q',header)==(kind,index,rows,CAPACITY+2*GUARD),'Marker identity/order'
        data=stream.read((CAPACITY+2*GUARD)*8)
        assert len(data)==(CAPACITY+2*GUARD)*8,'Truncated marker body'
        values=list(struct.unpack('<'+str(CAPACITY+2*GUARD)+'Q',data))
        result.append(dict(kind=kind,index=index,rows=rows,
            **sample_check(values,rows,rate,timing[index]['candidate_ms'] if kind else None)))
    assert stream.read(1)==b'','Trailing marker bytes'
    return result

def check(root,sha):
    p=json.loads((root/'plan.json').read_text())
    assert p['schema']=='synapse-lie.ssm-stages-component.v2'
    base=arrays.check(root,sha)  # Actual complete arrays, FP64 witnesses, graph and refusals.
    rate=identity_check([json.loads(x) for x in (root/'arrays.bin.gz.stages.jsonl').read_text().splitlines()])
    calibration=calibration_check([json.loads(x) for x in (root/'arrays.bin.gz.clock.jsonl').read_text().splitlines()],rate)
    with (root/'arrays.bin.gz.stages.bin').open('rb') as stream:
        stages=read_samples(stream,rate,base['timing']['pairs'])
    # The normal output/timing harness is reused, but this comparison measures
    # instrumentation perturbation. An apparent speedup is not an optimization.
    overhead=base.pop('timing');overhead.pop('improving_pairs')
    perturbation=perturbation_check(overhead)
    overhead['instrumentation_delta_pct']=overhead.pop('latency_delta_pct')
    overhead['instrumented_ms_per_call']=overhead.pop('candidate_ms_per_call')
    return dict(**base,wall_clock_khz=rate,stage_records=stages,instrumentation=overhead,
        performance_assessed=False,resource_cause_qualified=False,
        timer_calibration=calibration,timer_calibration_qualified=calibration['qualified'],
        perturbation=perturbation,
        stage_intervals_qualified=calibration['qualified'] and perturbation['qualified'],
        interpretation='Overlapping issued-work intervals. Interpret only if clock consistency and complete-operator perturbation qualify. No stall or bandwidth attribution.')

if __name__=='__main__':
    root=Path(sys.argv[1]);sha=sys.argv[2]
    result=dict(passed=False,plan_sha256=sha,model_inference=False,quality_assessed=False,performance_assessed=False)
    try:result.update(check(root,sha),passed=True)
    except Exception as exc:result['error']=repr(exc)
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result));raise SystemExit(0 if result['passed'] else 1)
