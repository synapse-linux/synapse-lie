# SPDX-License-Identifier: MIT
"""Full SSM arrays and independently calibrated issued-work intervals."""
import hashlib,importlib.util,json,math,statistics,struct
from pathlib import Path
def module(name,file):
 s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
original=module('buffer_stage_arrays','review-ssm-register-b.py')
legacy=module('buffer_stage_clocks','review-ssm-stages.py')
coefficient=module('buffer_stage_coefficients','review-ssm-q8-tap-cache.py')
SCHEMA='synapse-lie.ssm-current-stages-component.v1'
CAPACITY=17*64*8*8;GUARD=16;POISON=2**64-1

def identity_check(records):
 assert len(records)==1;rate=records[0].get('wall_clock_khz')
 assert type(rate)is int and rate>0
 assert records[0]==dict(schema='lie.ssm-current-stage-samples.v1',wall_clock_khz=rate,
   capacity_words=CAPACITY,guard_words=GUARD,marks_per_wave=8,
   timer='wall_clock64',store_completion_sampled=False)
 return rate

def sample_check(values,rows,rate,event_ms=None):
 assert type(rows)is int and 1024<=rows<=2049
 assert type(rate)is int and rate>0 and len(values)==CAPACITY+2*GUARD
 assert all(type(v)is int and 0<=v<=POISON for v in values)
 active=((rows+127)//128)*64*8*8
 assert all(v==POISON for v in values[:GUARD]+values[GUARD+active:])
 octets=[values[i:i+8]for i in range(GUARD,GUARD+active,8)]
 assert all(0<v[0]<v[-1]<POISON and all(a<=b for a,b in zip(v,v[1:]))for v in octets)
 span=(max(v[7]for v in octets)-min(v[0]for v in octets))/rate
 if event_ms is not None:
  assert type(event_ms)in(int,float)and math.isfinite(event_ms)and event_ms>0
  assert span<=event_ms*1.02+.01
 def describe(values):
  ordered=sorted(values);assert all(math.isfinite(v)and v>=0 for v in ordered)
  return dict(min=ordered[0],median=statistics.median(ordered),p95=ordered[math.ceil(len(ordered)*.95)-1],
   max=ordered[-1],unresolved_zero_tick_intervals=sum(v==0 for v in ordered))
 bounds={'first_lookahead_issue_ms':(0,1),'remaining_loop_to_barrier_ms':(1,6),
  'convolution_transpose_store_issue_ms':(6,7),'loop_before_middle_stage_ms':(1,2),
  'middle_commit_publish_ms':(2,3),'middle_next_lookahead_issue_ms':(3,4),
  'middle_matrix_to_barrier_ms':(4,5),'loop_after_middle_stage_ms':(5,6)}
 return dict(waves=len(octets),**{name:describe([(v[b]-v[a])/rate for v in octets])for name,(a,b)in bounds.items()},
  selected_K32_stage=40,all_wave_marker_span_ms=span,additive_latency=False,store_completion_included=False,
  pure_WMMA_or_reconstruction_latency=False)

def read_samples(stream,rate,timing):
 rows=[(0,i,n)for i,n in enumerate(original.arrays.ROWS)]+[(1,i,2048)for i in range(8)]
 out=[]
 for kind,index,n in rows:
  assert struct.unpack('<4Q',stream.read(32))==(kind,index,n,CAPACITY+2*GUARD)
  raw=stream.read((CAPACITY+2*GUARD)*8);assert len(raw)==(CAPACITY+2*GUARD)*8
  values=list(struct.unpack('<'+str(CAPACITY+2*GUARD)+'Q',raw))
  out.append(dict(kind=kind,index=index,rows=n,
   **sample_check(values,n,rate,timing[index]['candidate_ms']if kind else None)))
 assert stream.read(1)==b''
 return out

def check(root,want):
 root=Path(root);raw=(root/'plan.json').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==want
 p=json.loads(raw);assert p['schema']==SCHEMA
 symbols=p['function_symbols'];assert set(symbols)=={'parent','candidate','boundary'}
 assert 'DenseF16SsmGrid4FixedKernelILi256ELi128ELi2ELi8ELi1E'in symbols['parent']
 assert 'DenseF16SsmCurrentStagesKernelILb1ELi256ELi128ELi2ELi8ELi1E'in symbols['candidate']
 assert 'SsmConvBoundaryKernel'in symbols['boundary']
 result=original.check(root,want,schema=SCHEMA)
 coefficients=coefficient.coefficients_check((root/'arrays.bin.gz.coefficients.bin').read_bytes())
 rate=identity_check([json.loads(x)for x in(root/'arrays.bin.gz.stages.jsonl').read_text().splitlines()])
 calibration=legacy.calibration_check([json.loads(x)for x in(root/'arrays.bin.gz.clock.jsonl').read_text().splitlines()],rate)
 timing=result['timing'];perturbation=legacy.perturbation_check(timing)
 with(root/'arrays.bin.gz.stages.bin').open('rb')as stream:stages=read_samples(stream,rate,timing['pairs'])
 # Qualified observation is distinct from numerical success and optimization.
 # The outer frozen review decides whether unqualified observation fails its gate.
 result.update(performance_assessed=False,optimization_speedup_claim=False,
   changed_graph_coefficients_independently_checked=coefficients,
   timer_calibration=calibration,timer_calibration_qualified=calibration['qualified'],
   instrumentation_perturbation=perturbation,stage_records=stages,wall_clock_khz=rate,
   stage_intervals_qualified=calibration['qualified']and perturbation['qualified'],
   resource_cause_qualified=False,store_completion_sampled=False)
 return result

if __name__=='__main__':
 import sys,traceback
 root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
 try:out.update(check(root,want),passed=True)
 except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
 (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
