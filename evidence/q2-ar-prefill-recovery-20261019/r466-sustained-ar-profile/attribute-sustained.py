# SPDX-License-Identifier: MIT
"""Reconcile complete sustained traces and rank phases, steps and kernel families."""
import argparse,collections,csv,hashlib,importlib.util,json,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
KEYS=('kernel_ns','union_ns','span_ns','gap_ns','overlap_ns')
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def classifier(plan):
 m=module('retained_stage_math',H.parent/'r417-selected-context-costs/analyze.py')
 original=m.classify
 def current(name,grid):
  if name.startswith('(anonymous namespace)::IndexerQueryFloatCarry4Score('):return 'Indexer score and mark'
  if name==plan['candidate_hc_kernel']:name=plan['native_hc_kernel']
  return original(name,grid)
 m.classify=current
 return m

def partition(rows,depth,want_steps):
 assert rows and type(want_steps)is int and want_steps>0
 seen=set();chunks=[];steps=[];initial=[];phase=None
 for row in sorted(rows,key=lambda x:(int(x['Start_Timestamp']),int(x['End_Timestamp']))):
  key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
  assert 0<=int(row['Start_Timestamp'])<int(row['End_Timestamp'])
  if '::EmbedKernel('in row['Kernel_Name']:
   grid=int(row['Grid_Size_X'])
   if grid==2048*256:
    assert not steps;chunks.append([]);phase='prefill'
   else:
    assert grid==256 and len(chunks)==depth//2048;steps.append([]);phase='decode'
  (chunks[-1]if phase=='prefill'else steps[-1]if phase=='decode'else initial).append(row)
 assert len(chunks)==depth//2048 and len(steps)==want_steps
 for step in steps:
  counts=collections.Counter(x['Kernel_Name']for x in step)
  for marker in ['::RouterTopKKernel<512u>','::MoeEpilogueKernel(']:
   assert sum(n for name,n in counts.items()if marker in name)==48
 assert len(initial)+sum(map(len,chunks))+sum(map(len,steps))==len(rows)
 return initial,chunks,steps

def attribute(path,proof,m,want_steps=128):
 assert sha(path)==proof['sha256']
 with path.open()as f:rows=list(csv.DictReader(f))
 initial,chunks,steps=partition(rows,proof['depth'],want_steps)
 prefill=[x for c in chunks for x in c];decode=[x for s in steps for x in s]
 for phase,events in [('prefill',prefill),('decode',decode)]:
  total=m.stats(events,proof['depth']if phase=='prefill'else len(steps))
  assert all(total[k]==proof[phase][k]for k in KEYS),phase
 phases=[];families=[];kernels=[];step_rows=[]
 definitions=[('full_prefix_prefill',prefill,proof['depth']),('final_prefill_chunk',chunks[-1],2048),
  ('AR_all_steps',decode,len(steps)),('AR_chronological_first',steps[0],1)]
 if len(steps)>1:definitions.append(('AR_remaining_steps',[x for s in steps[1:]for x in s],len(steps)-1))
 for phase,events,divisor in definitions:
  identity=dict(depth=proof['depth'],candidate=proof['candidate'],phase=phase,divisor=divisor)
  total,fs,ks=m.summarize(events,divisor,identity)
  assert all(x['family']!='UNCLASSIFIED'for x in fs)
  assert sum(x['kernel_ns']for x in fs)==sum(x['kernel_ns']for x in ks)==total['kernel_ns']
  assert sum(x['calls']for x in fs)==sum(x['calls']for x in ks)==total['calls']
  assert total['kernel_ns']-total['overlap_ns']+total['gap_ns']==total['span_ns']
  phases.append(total);families.extend(fs);kernels.extend(ks)
 for index,events in enumerate(steps):
  values=m.stats(events,1)
  if want_steps==128:assert all(values[k]==proof['steps'][index]['intervals'][k]for k in KEYS)
  step_rows.append(dict(depth=proof['depth'],candidate=proof['candidate'],step=index,
   physical_input_position=proof['depth']+index,**values))
 return dict(phases=phases,families=families,kernels=kernels,steps=step_rows,
  initial_dispatches=len(initial),derived_steps=len(steps))

def ready():
 driver=load(H/'actual-window-driver-result.json');assert driver['actual_child_exit_code']==0 and driver['error']is None and not driver['timeout']
 verified=load(H/'verification.json');replay=load(H/'independent-exact-CPU-replay.json')
 assert verified['passed']and verified['external_passed']and replay['passed']and replay['saved_review_exactly_reproduced']
 p=load(H/'window-plan.json');r=H/p['label'];strong=load(r/'strong-closure.json')
 assert strong['passed']and strong['independent_review_exit_code']==0
 assert sha(r/'strong-closure.json')==verified['strong_sha256']==replay['strong_sha256']
 assert sha(r/'release.json')==verified['release_sha256']
 saved=load(r/'independent-review.json');assert saved['passed']and saved['actual_profiled_AR_steps']==512
 assert sha(r/'independent-review.json')==strong['independent_review_sha256']
 return p,r,strong,saved

def csv_write(path,rows):
 assert rows and not path.exists()
 with path.open('x',newline='')as f:
  out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');out.writeheader();out.writerows(rows)

def check_history():
 old=H.parent/'r463-hc-fixed-surface-model256k';p=load(old/'window-plan.json');r=old/p['label'];s=load(r/'strong-closure.json');v=load(old/'verification.json')
 assert v['passed']and sha(r/'strong-closure.json')==v['strong_sha256'];m=classifier(p)
 rows=[]
 for index,name in enumerate(p['cases'][:6]):
  f=r/(str(index)+'-'+name+'-case-review.json');assert sha(f)==s['artifact_hashes'][f.name]
  proof=load(f);path=r/proof['path'];assert sha(path)==s['artifact_hashes'][proof['path']]
  a=attribute(path,proof,m,want_steps=1);assert a['derived_steps']==1
  rows.append(dict(depth=proof['depth'],candidate=proof['candidate'],phases=len(a['phases']),
   family_rows=len(a['families']),unknown_calls=0,unknown_ns=0,trace_sha256=proof['sha256']))
 # Independent end-to-end128-step parser/divisor fixture from actual cold rows.
 # Repetition and the injected200ms pause are synthetic, never GPU evidence.
 cold=load(r/'0-profile-control-8192-case-review.json')
 with(r/cold['path']).open()as stream:raw=list(csv.DictReader(stream))
 initial,chunks,steps=partition(raw,8192,1);step=steps[0]
 prefix=initial+[x for chunk in chunks for x in chunk]
 start=min(int(x['Start_Timestamp'])for x in step);end=max(int(x['End_Timestamp'])for x in step)
 base=max(int(x['End_Timestamp'])for x in prefix)+1000;derived=list(prefix)
 for i in range(128):
  offset=base-start+i*(end-start+1000)+(200000000 if i>=64 else 0)
  for source in step:
   x=dict(source)
   for key in ['Start_Timestamp','End_Timestamp']:x[key]=str(int(x[key])+offset)
   derived.append(x)
 for i,x in enumerate(derived):x['Dispatch_Id']=str(i+1)
 gate=module('frozen_sustained_trace_gate',H/'profile-review.py')
 with tempfile.TemporaryDirectory(prefix='CPU-sustained-attribution-',dir=H)as temp:
  path=Path(temp)/'explicitly-synthetic-kernel-trace.csv'
  with path.open('w')as stream:
   writer=csv.DictWriter(stream,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(derived)
  synthetic=gate.trace_check(path,False,p,8192)
  a=attribute(path,synthetic,m)
  assert len(a['steps'])==128
  all_steps=next(x for x in a['phases']if x['phase']=='AR_all_steps')
  remaining=next(x for x in a['phases']if x['phase']=='AR_remaining_steps')
  assert all_steps['divisor']==128 and remaining['divisor']==127
  assert all_steps['kernel_ns']==cold['decode']['kernel_ns']*128
  assert sum(s['kernel_ns']for s in a['steps'])==all_steps['kernel_ns']
  assert synthetic['between_step_gaps_ns'][63]==200001000
  refused_divisor=False
  try:partition(derived,8192,127)
  except AssertionError:refused_divisor=True
  assert refused_divisor
 refused=False
 try:ready()
 except(FileNotFoundError,AssertionError):refused=True
 assert refused,'History check must precede a qualified current run'
 record=dict(passed=True,CPU_only=True,new_GPU_work=False,actual_sustained_AR_measured=False,
  six_actual_hash_bound_cold_profiles=rows,missing_current_closure_refused=True,
  full128_step_divisor_and_127_remainder_checked=True,
  explicitly_synthetic_200ms_gap_preserved=True,wrong127_step_divisor_refused=True,
  source_sha256={str(f.relative_to(R)):sha(f)for f in [Path(__file__),H.parent/'r417-selected-context-costs/analyze.py',H.parent/'r363-current-normal-stage-costs/analyze.py',H.parent/'r253-iq2-commit-model128k/families.py']})
 (H/'attribution-method.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))

def main():
 p,r,strong,saved=ready();m=classifier(p);result=dict(phases=[],families=[],kernels=[],steps=[])
 for profile in saved['profiles']:
  path=r/profile['path'];assert sha(path)==strong['artifact_hashes'][profile['path']]
  a=attribute(path,profile,m)
  for key in result:result[key].extend(a[key])
 for key,values in result.items():csv_write(H/('R466-'+key.upper()+'.csv'),values)
 record=dict(passed=True,plan_sha256=sha(H/'window-plan.json'),strong_sha256=sha(r/'strong-closure.json'),
  phase_rows=len(result['phases']),family_rows=len(result['families']),kernel_rows=len(result['kernels']),
  all512_step_rows=len(result['steps']),unknown_ns=0,unknown_calls=0,performance_assessed=False,
  historical_stall_cause_identified=False,graph_API_or_replay_route_proven=False,
  source_method_sha256=sha(H/'attribution-method.json'),reader_sha256=sha(Path(__file__)))
 (H/'closed-sustained-attribution.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-history',action='store_true');a=parser.parse_args()
 check_history()if a.check_history else main()
