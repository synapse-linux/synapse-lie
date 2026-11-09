# SPDX-License-Identifier: MIT
"""New cost-frame refusals only; synthetic metadata is not model evidence."""
import ast,copy,hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=load('cost_scope',H/'window-runner.py');review=load('cost_review',H/'review.py')
p=read(H/'validation-fixture.json');m.validate(p)
refused=[]
for key,bad in [('label','wrong'),('model_inference',False),('GPU_masked',True),('future_grant',True),('leases',['x']),('ports',[8000]),('cpu_limit_mc',110000),('new_host_compile_or_link',True),('case_specs',[]),('performance_assessed',False),('profiler_used',True),('model_clients',{})]:
 q=copy.deepcopy(p);q[key]=bad
 try:m.validate(q)
 except AssertionError:refused.append(key)
 else:raise AssertionError('Wrong cost scope accepted: '+key)
assert len(refused)==12
prior=H.parent/'r900-original-f32-model-diagnostic/lie-original-f32-model-diagnostic-20261109-r900'
guard=load('retained_event_methods',H/'q8-weight-hint-normal-model-gates.py')
tokens=read(H/'tokens.json');positive=[];negative=[]
for mode,index in [('ar',0),('mtp',1)]:
 events=[json.loads(x)for x in(prior/f'{index}-{mode}.jsonl').read_text().splitlines()]
 events[0]=copy.deepcopy(p['expected_identity'][mode])
 one=lambda n:next(x for x in events if x['event']==n)
 inp=one('input');inp['prompt_tokens']=2048;inp['physical_ids']=tokens[:2048];inp['physical_ids_sha256']=p['input_prefix_sha256']
 job=one('job');point=one('walk_point')
 job.update(prompt_tokens=2048,prefill_tokens=2048,output_tokens=128,prefill_calls=1,
   output_ids=(job['output_ids']*32),decode_calls=128 if mode=='ar'else 64)
 point.update(prompt_tokens=2048,prefill_tokens=2048,output_tokens=128)
 # These records are deliberately synthetic protocol fixtures, not observations
 # of 128-token original generation or timing measurements.
 review.frame(events,p['expected_identity'][mode],tokens,mode=='mtp',guard);positive.append(mode)
 for key in ['wrong_chunk','short_output','negative_phase','cached_input','draft_bool','bad_MTP_mode']:
  changed=copy.deepcopy(events);j=next(x for x in changed if x['event']=='job');pt=next(x for x in changed if x['event']=='walk_point')
  if key=='wrong_chunk':j['prefill_chunk']=1024
  elif key=='short_output':j['output_ids']=j['output_ids'][:-1]
  elif key=='negative_phase':pt['prefill_ns']=-1
  elif key=='cached_input':j['cached_tokens']=1
  elif key=='draft_bool':j['mtp_drafted_tokens']=True
  else:j['mtp_drafted_tokens']=1 if mode=='ar'else 0;j['mtp_accepted_tokens']=0
  try:review.frame(changed,p['expected_identity'][mode],tokens,mode=='mtp',guard)
  except (AssertionError,ValueError):negative.append(mode+'/'+key)
  else:raise AssertionError('Wrong frame accepted: '+mode+'/'+key)
assert len(positive)==2 and len(negative)==12
assert (H/'owned-helpers.py').read_bytes()==(H.parent/'r900-original-f32-model-diagnostic/owned-helpers.py').read_bytes()
assert (H/'model_walk_rates.py').read_bytes()==(H.parents[2]/'tools/qualification/model_walk_rates.py').read_bytes()
for path in H.glob('*.py'):ast.parse(path.read_text())
for spec in p['case_specs']:
 argv=p['case_argv'][spec['name']]
 assert argv[argv.index('--ctx-start')+1]==argv[argv.index('--ctx-max')+1]=='2048'
 assert argv[argv.index('--gen-tokens')+1]=='128'and'rocprofv3'not in ' '.join(argv)
 assert ('--mtp'in argv)==(spec['mode']=='mtp')
# Replay the exact native 2K frame that exposed R901's JSON/uint32 contract error.
actual=H.parent/'r901-original-f32-cost2k/lie-original-f32-cost2k-20261109-r901'
actual_events=[json.loads(x)for x in(actual/'00-ar-control-warmup.jsonl').read_text().splitlines()]
actual_point=review.frame(actual_events,p['expected_identity']['ar'],tokens,False,guard)
assert actual_point['context']==2048
native_refused=[]
for kind in ('json_digest','corrupt_digest','reordered_ids','boolean_ID'):
 changed=copy.deepcopy(actual_events);inp=next(x for x in changed if x['event']=='input')
 if kind=='json_digest':inp['physical_ids_sha256']=hashlib.sha256(json.dumps(tokens[:2048],separators=(',',':')).encode()).hexdigest()
 elif kind=='corrupt_digest':inp['physical_ids_sha256']='0'*64
 elif kind=='reordered_ids':inp['physical_ids']=list(reversed(inp['physical_ids']))
 else:inp['physical_ids'][0]=True
 try:review.frame(changed,p['expected_identity']['ar'],tokens,False,guard)
 except (AssertionError,ValueError):native_refused.append(kind)
 else:raise AssertionError('Wrong saved native input accepted: '+kind)
assert len(native_refused)==4
names=sorted({n for n in p['staged_sha256']if n.endswith('.py')}|{'launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py'})
result=dict(passed=True,CPU_only=True,new_GPU_work=False,new_scope_mutations_refused=refused,
 synthetic_frame_positive_modes=positive,synthetic_wrong_frames_refused=negative,
 synthetic_frames_not_original_model_or_performance_evidence=True,
 actual_native_frame_replayed=True,actual_native_input_mutations_refused=native_refused,
 original_lifecycle_helpers_exact=True,rate_arithmetic_byte_exact=True,
 source_sha256={n:sha(H/n)for n in names},future_grant=False)
(H/'scope-method-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,scope_refusals=12,frame_refusals=12,GPU_used=False)))
