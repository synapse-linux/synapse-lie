# SPDX-License-Identifier: MIT
"""CPU-only rejecting synthetic records for the shared four-query indexer model-delivery receiver/reviewer."""
import ast,copy,csv,hashlib,importlib.util,io,json,os,shutil,subprocess,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
load=lambda p:json.loads(Path(p).read_text())
def module(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=module('review',H/'review.py');c=module('case',H/'core-case.py');w=module('receiver',H/'window-runner.py')
p=load(H/'draft.json');negative=[]
def reject(name,fn):
 try:fn()
 except(AssertionError,RuntimeError,ValueError,KeyError,IndexError):negative.append(name)
 else:raise AssertionError('accepted '+name)
w.validate_scope(p,H/'not-created',method_only=True);assert m.expected_specs()==w.expected_specs()
for key,value in [('whole_seconds',13001),('per_command_seconds',1501),('leases',['fake']),('future_grant',True),('cpu_limit_mc',100001),('new_model_processes',11),('fresh_process_warmups',1),('execute_case_indices',list(range(11))),('normal_default_changed',False),('no_feature_override',False),('same_binary',True),('same_executable_path',True),('reference_is_retained_qualified_control',False),('candidate_requires_no_indexer_override',False),('control_carry_environment',{}),('candidate_binary_sha256','0'*64),('reuse_previous_measurements',True),('MTP_optimization_paused',False),('context',262274),('chunk',1024),('tg',1),('walk_ctx_max',131072),('walk_step',4096),('profile_tg',128),('profile_depths',[2048,16384,262144]),('normal_feature_frontiers',[2048,4096,6144]),('carry_frontiers',[8192]),('carry_environment','wrong'),('case_seconds',{}),('score_geometry',{}),('target_calls_after_first_chunk',47),('loaded_image_scope_by_arm',{'OFF':['parent'],'ON':['candidate']}),('parent_binary_sha256','0'*64),('query_reuse_by_arm',{'OFF':4,'ON':2}),('control_score',p['candidate_score']),('candidate_requires_no_hc_override',False)]:
 q=copy.deepcopy(p);q[key]=value;reject('scope '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))
for label,edit in [('order',lambda q:q['case_specs'].reverse()),('bool',lambda q:q['case_specs'][0].__setitem__('candidate',0)),('source',lambda q:q['case_specs'][1].__setitem__('binary','qwen-control')),('depth',lambda q:q['case_specs'][5].__setitem__('start',131072))]:
 q=copy.deepcopy(p);edit(q);reject('descriptor '+label,lambda:w.validate_scope(q,H/'not-created',method_only=True))
reject('draft cannot admit live',lambda:w.validate_scope(p,H/'not-created'))
old=(E/'r407-indexer-carry-normal256k/window-runner.py').read_text();new=(H/'window-runner.py').read_text();trees=[{n.name:n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}for s in [old,new]]
changed={'main','stage_bundle','validate_scope','expected_specs'}
for name in set(trees[0])-changed:assert ast.dump(trees[0][name])==ast.dump(trees[1][name]),name
expected=old
expected_tree={n.name:n for n in ast.parse(expected).body if isinstance(n,ast.FunctionDef)}
for name in ['main','stage_bundle']:assert ast.dump(expected_tree[name])==ast.dump(trees[1][name]),name

prior=E/'r392-iq2-feature-wide-model8k';pp=load(prior/'window-plan.json');pr=prior/pp['label'];proof=load(pr/'strong-closure.json')
source=pr/'3-historical-warmup.jsonl';assert m.sha(source)==proof['artifact_hashes'][source.name]
profile_method=load(H/'profile-method-checks.json')
assert profile_method['passed']and profile_method['rejecting_controls']>=35
assert profile_method['profile_source_sha256']==m.sha(H/'profile-review.py')
fixture_node=next(n for n in ast.parse((H/'test-profile-method.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='fixture')
fixture_scope={'p':p}
exec(compile(ast.Module(body=[fixture_node],type_ignores=[]),'retained-CPU-trace-fixture','exec'),fixture_scope)
trace_fixture=fixture_scope['fixture'];fields=list(trace_fixture(8192,False)[0])
base_rows=[json.loads(x)for x in source.read_text().splitlines()];tokens=json.loads((R/p['local_inputs']['tokens.json']).read_text())
profile_source=pr/'0-profile-rebuilt.jsonl';assert m.sha(profile_source)==proof['artifact_hashes'][profile_source.name]
profile_rows=[json.loads(x)for x in profile_source.read_text().splitlines()]
reference=load(H/'reference-frontiers.json')
with tempfile.TemporaryDirectory(prefix='method-',dir=H)as tmp:
 r=Path(tmp)
 for name,path in p['local_inputs'].items():
  if name.startswith('qwen-'):os.link(R/path,r/name)
  else:shutil.copyfile(R/path,r/name)
 (r/'plan.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
 def write_trace(path,spec):
  with path.open('w')as f:
   writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(trace_fixture(spec['start'],spec['candidate']))
 def walk_rows():
  rows=[dict(p['expected_identity'])]+[copy.deepcopy(x)for x in base_rows if x['event']=='core_ready']
  for i,n in enumerate(m.DEPTHS):
   group={kind:copy.deepcopy([x for x in base_rows if x['event']==kind][min(i,3)])for kind in ['input','job','sample','walk_point']}
   group['input']['physical_ids']=tokens[:n]
   for kind in ['job','walk_point']:
    q=group[kind];q['prompt_tokens']=n;q['cached_tokens']=n-2048
   group['job']['output_ids']=reference['points'][i]['native_output_ids']
   for kind,payload,capture in [('job','checkpoint_payload_bytes','checkpoint_capture_ns'),('walk_point','snapshot_payload_bytes','checkpoint_capture_ns')]:
    q=group[kind]
    if n==m.DEPTHS[-1]:q[payload]=q[capture]=0
    elif not q[payload]:q[payload]=100000;q[capture]=100
   rows.extend(group[kind]for kind in ['input','job','sample','walk_point'])
  rows.extend(copy.deepcopy(x)for x in base_rows if x['event']=='kernel_dispatch');rows.append(dict(event='complete',exit_code=0));return rows
 for i,spec in enumerate(m.expected_specs()):
  stem=str(i)+'-'+spec['name']
  if spec['profiled']:
   rows=copy.deepcopy(profile_rows);rows[0]=dict(p['expected_identity'],ctx_start=spec['start'],ctx_max=spec['maximum'],frontier_count=1,output_limit=1)
   for x in rows:
    if x['event']=='input':x['physical_ids']=tokens[:spec['start']]
    elif x['event']in ['job','walk_point']:
     x['prompt_tokens']=x['prefill_tokens']=spec['start'];x['cached_tokens']=0
     if x['event']=='job':x['output_ids']=reference['points'][spec['start']//2048-1]['native_output_ids'][:1]
   d=r/(stem+'-profile');d.mkdir();write_trace(d/'fixture_kernel_trace.csv',spec)
  else:rows=walk_rows()
  (r/(stem+'.jsonl')).write_text('\n'.join(json.dumps(x)for x in rows)+'\n')
  (r/(stem+'-command.json')).write_text(json.dumps(c.command_record(r,i,p)))
  (r/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None)))
  (r/(stem+'.log')).write_text('LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0\n')
  (r/(stem+'-storage.json')).write_bytes((r/'created-storage.json').read_bytes())
  image=c.prepare_images(r,i,p);roles=['parent','candidate'];targets=[]
  for role in roles:
   raw_image=(image/('expected-'+role+'.hsaco')).read_bytes()
   (image/('loaded-'+role+'-storage.hsaco')).write_bytes(raw_image)
   targets.append(dict(name=role,expected_prefix_bytes=len(raw_image),loaded_storage_bytes=len(raw_image)))
  (image/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=35,targets=targets)))
 # Six historical hash-bound selected-two-query profiles and separate CPU trace fixtures passed above.
 result=m.check(r,m.sha(r/'plan.json'));assert result['passed']and result['actual_original_model_frontiers']==774
 assert all(x['PP_delta_percent']==x['AR_delta_percent']==0 for x in result['points'])
 altered=copy.deepcopy(result['runs'])
 for run in altered:
  if run['candidate']:
   for point in run['points']:point['prefill_ns']*=2
 assert all(abs(x['PP_delta_percent']+50)<1e-10 for x in m.rates(altered))
 for i in range(12):
  stem=str(i)+'-'+p['cases'][i];f=r/(stem+'-command.json');raw=f.read_bytes();v=json.loads(raw)
  for label,edit in [('wrong-carry-arm',lambda q:q['env_delta'].__setitem__('LIE_DIAG_INDEXER_FLOAT_CARRY','0'if p['case_specs'][i]['candidate']else'1')),('force-feature',lambda q:q['env_delta'].__setitem__('LIE_DIAG_IQ2_FEATURE_WIDE','1')),('force-native',lambda q:q['env_delta'].__setitem__('LIE_DIAG_IQ2_DIRECT_COMMIT','0')),('binary',lambda q:q['argv'].__setitem__(q['argv'].index(str(r/p['case_specs'][i]['binary'])),str(r/'wrong-binary'))),('cache',lambda q:q['argv'].__setitem__(q['argv'].index('--kv-cache-ram-mb')+1,'4096')),('chunk',lambda q:q['argv'].__setitem__(q['argv'].index('--prefill-chunk')+1,'4096'))]:
   q=copy.deepcopy(v);edit(q);f.write_text(json.dumps(q));reject(stem+' '+label,lambda:m.command(r,i,p))
  for field in ['LIE_DIAG_INDEXER_FLOAT_CARRY','LIE_DIAG_HC_MOE_REGISTER_EVEN']:
   for value in ['0','1','invalid']:
    q=copy.deepcopy(v);q['env_delta'][field]=value;f.write_text(json.dumps(q));reject(stem+' forbidden-override-'+field+'-'+value,lambda:m.command(r,i,p))
  q=copy.deepcopy(v);q['same_binary']=True;f.write_text(json.dumps(q));reject(stem+' wrong-binary-family',lambda:m.command(r,i,p))
  f.write_bytes(raw)
 for i in range(6,12):
  stem=str(i)+'-'+p['cases'][i];f=r/(stem+'.jsonl');raw=f.read_bytes();rows=[json.loads(x)for x in raw.splitlines()]
  for label,edit in [('tail-input',lambda q:[x for x in q if x['event']=='input'][-1]['physical_ids'].__setitem__(0,-1)),('tail-output',lambda q:[x for x in q if x['event']=='job'][-1]['output_ids'].__setitem__(0,-1)),('zero-PP',lambda q:[x for x in q if x['event']=='walk_point'][-1].__setitem__('prefill_ns',0)),('MTP',lambda q:[x for x in q if x['event']=='job'][-1].__setitem__('mtp_accepted_tokens',1))]:
   q=copy.deepcopy(rows);edit(q);f.write_text('\n'.join(json.dumps(x)for x in q)+'\n');reject(stem+' '+label,lambda:m.check_case(r,i,p))
  f.write_bytes(raw)
 f=r/'2-profile-control-16384-profile/fixture_kernel_trace.csv';raw=f.read_bytes()
 with f.open()as stream:good=list(csv.DictReader(stream))
 for label,edit in [('four-in-two-control',lambda q:next(x for x in q if x['Kernel_Name']==p['control_score']).__setitem__('Kernel_Name',p['candidate_score'])),('wrong-grid',lambda q:next(x for x in q if x['Kernel_Name']==p['native_score']).__setitem__('Grid_Size_X','65536')),('missing-mark',lambda q:q.remove(next(x for x in q if x['Kernel_Name']==p['native_mark']))),('bad-span',lambda q:q[0].__setitem__('End_Timestamp',q[0]['Start_Timestamp'])),('duplicate-dispatch',lambda q:q[1].__setitem__('Dispatch_Id',q[0]['Dispatch_Id']))]:
  q=copy.deepcopy(good);edit(q)
  with f.open('w')as stream:
   wr=csv.DictWriter(stream,fieldnames=fields);wr.writeheader();wr.writerows(q)
  reject('trace '+label,lambda:m.profile_check(r,2,p))
 f.write_bytes(raw)
 for index,needle,replacement in [(4,p['control_score'],p['candidate_score']),(5,p['candidate_score'],p['control_score'])]:
  f=r/(str(index)+'-'+p['cases'][index]+'-profile/fixture_kernel_trace.csv');raw=f.read_bytes()
  with f.open()as stream:good=list(csv.DictReader(stream))
  q=copy.deepcopy(good);target=[x for x in q if x['Kernel_Name']==needle][-1];target['Kernel_Name']=replacement
  with f.open('w')as stream:
   wr=csv.DictWriter(stream,fieldnames=fields);wr.writeheader();wr.writerows(q)
  reject('256K last-chunk late inversion '+str(index),lambda:m.profile_check(r,index,p));f.write_bytes(raw)
 image=r/'7-candidate-warmup-images/loaded-candidate-storage.hsaco';raw=image.read_bytes();image.write_bytes((r/'expected-parent.hsaco').read_bytes());reject('wrong-loaded-image',lambda:m.storage_images(r,7,p));image.write_bytes(raw)
 ledger=copy.deepcopy(result['profiles'][1]);ledger['target_ns']+=1;reject('incomplete-kernel-ledger',lambda:m.timing_ledger(result['profiles'][0],ledger,p))
 ledger=copy.deepcopy(result['profiles'][1]);ledger['prefill']['span_ns']+=1;reject('incomplete-span-ledger',lambda:m.timing_ledger(result['profiles'][0],ledger,p))
 # Full in-memory sender/archive/receiver roundtrip; no subprocess workload.
 def bundle(names):
  b=io.BytesIO()
  with tarfile.open(fileobj=b,mode='w')as tar:
   for name in names:
    src=r/name;info=tarfile.TarInfo(name);info.size=src.stat().st_size
    with src.open('rb')as stream:tar.addfile(info,stream)
  b.seek(0);return b
 target=r/'stage-roundtrip';target.mkdir();oldin=w.sys.stdin
 try:w.sys.stdin=types.SimpleNamespace(buffer=bundle(p['staged_sha256']));w.stage_bundle(target,p)
 finally:w.sys.stdin=oldin
 assert set(x.name for x in target.iterdir())==set(p['staged_sha256'])
 for n,want in p['staged_sha256'].items():assert m.sha(target/n)==want
 for label,names in [('missing',list(p['staged_sha256'])[:-1]),('duplicate',list(p['staged_sha256'])+[next(iter(p['staged_sha256']))])]:
  target=r/('bad-'+label);target.mkdir()
  try:w.sys.stdin=types.SimpleNamespace(buffer=bundle(names));reject('archive '+label,lambda:w.stage_bundle(target,p))
  finally:w.sys.stdin=oldin
 preflights=[]
 for name in ['qwen-control','qwen-candidate']:
  env=dict(os.environ,ROCR_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
  q=subprocess.run([r/name,'--suite','core','--build-info'],env=env,capture_output=True,timeout=30);assert q.returncode==0
  preflights.append(dict(binary=name,actual_exit_code=q.returncode,stdout_sha256=hashlib.sha256(q.stdout).hexdigest()))
 assert m.check(r,m.sha(r/'plan.json'))==result
out=dict(passed=True,GPU_used=False,model_inference=False,explicitly_synthetic_12_case_records=True,negative_controls=negative,unchanged_owner_functions=len(set(trees[0])-changed),main_exact_R407_two_binary_preflights=True,stage_only_exact_inventory_change=True,complete_archive_roundtrip=True,stage_files=14,masked_executable_preflights=preflights,rate_and_complete_trace_ledgers_checked=True,actual_fallback_per_chunk_oracle_checked=True,hash_bound_actual_selected_two_query_profiles=6,additional_trace_rejections=profile_method['rejecting_controls'],qualified_IQ2_context_policy_preserved=True,unchanged_indexer_selection_envelope=True,actual_four_query_launch_oracle_checked=True,all_other_geometry_oracle_checked=True,source_sha256={f.name:m.sha(f)for f in H.glob('*.py')if f.name!='freeze-plan.py'})
(H/'method-fixture.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k not in ['negative_controls','source_sha256']},sort_keys=True));print('rejecting_controls',len(negative))
