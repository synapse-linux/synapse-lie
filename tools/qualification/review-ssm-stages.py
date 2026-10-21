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
    assert p['schema']=='synapse-lie.ssm-stages-component.v1'
    base=arrays.check(root,sha)  # Actual complete arrays, FP64 witnesses, graph and refusals.
    rate=identity_check([json.loads(x) for x in (root/'arrays.bin.gz.stages.jsonl').read_text().splitlines()])
    with (root/'arrays.bin.gz.stages.bin').open('rb') as stream:
        stages=read_samples(stream,rate,base['timing']['pairs'])
    # The normal output/timing harness is reused, but this comparison measures
    # instrumentation perturbation. An apparent speedup is not an optimization.
    overhead=base.pop('timing');overhead.pop('improving_pairs')
    overhead['instrumentation_delta_pct']=overhead.pop('latency_delta_pct')
    overhead['instrumented_ms_per_call']=overhead.pop('candidate_ms_per_call')
    return dict(**base,wall_clock_khz=rate,stage_records=stages,instrumentation=overhead,
        performance_assessed=False,resource_cause_qualified=False,
        timer_calibration_qualified=False,
        interpretation='Issued-work intervals only; independent clock calibration and perturbation assessment remain required.')

if __name__=='__main__':
    root=Path(sys.argv[1]);sha=sys.argv[2]
    result=dict(passed=False,plan_sha256=sha,model_inference=False,quality_assessed=False,performance_assessed=False)
    try:result.update(check(root,sha),passed=True)
    except Exception as exc:result['error']=repr(exc)
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result));raise SystemExit(0 if result['passed'] else 1)
