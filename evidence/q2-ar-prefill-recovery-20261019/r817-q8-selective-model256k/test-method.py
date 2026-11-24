# SPDX-License-Identifier: MIT
"""CPU-only rejecting model records/traces; never model inference evidence."""
import ast,copy,csv,hashlib,importlib.util,io,json,os,shutil,subprocess,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;OLD=E/'r720-attention-tagged-normal-model256k'
load=lambda p:json.loads(Path(p).read_text())
def module(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=module('fixed_review',H/'review.py');c=module('case',H/'core-case.py');w=module('keeper',H/'window-runner.py')
p=load(H/'method-draft.json');negative=[]
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
def reject(name,f):
 try:f()
 except(AssertionError,RuntimeError,ValueError,KeyError,IndexError,TypeError):negative.append(name)
 else:raise AssertionError('accepted '+name)
def functions(path):return {n.name:ast.dump(n)for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
a,b=functions(OLD/'window-runner.py'),functions(H/'window-runner.py')
owned=set(a)-{'expected_specs','validate_scope'}
assert len(owned)==24 and all(a[n]==b[n]for n in owned)
assert p['review_seconds']==300

assert (H/'walk-review.py').read_bytes()==(OLD/'walk-review.py').read_bytes()
assert functions(H/'profile-review.py')['totals']==functions(E/'r746-q8-cu-mode-model256k/profile-review.py')['totals']
assert 'hc_ready' in functions(H/'review.py')
assert m.expected_specs()==w.expected_specs()==p['case_specs']
assert p['staged_sha256']['qwen-control']==p['control_binary_sha256']
assert p['staged_sha256']['qwen-candidate']==p['candidate_binary_sha256']
assert p['control_binary_sha256']!=p['candidate_binary_sha256']
assert all(s['binary']==('qwen-candidate'if s['candidate']else'qwen-control')for s in p['case_specs'])
assert p['same_binary']is False and p['same_executable_path']is False and p['candidate_is_normal_default']is False
w.validate_scope(p,H/'not-created',method_only=True)
reject('draft cannot admit',lambda:w.validate_scope(p,H/'not-created'))
node=next(x for x in ast.parse((H/'window-runner.py').read_text()).body if isinstance(x,ast.FunctionDef)and x.name=='validate_scope')
fixed=ast.literal_eval(next(x.value for x in node.body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in x.targets)))
for key in fixed:
 q=copy.deepcopy(p);q[key]=0 if p[key] is None else None;reject('scope '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))
for key in ['local_inputs','staged_sha256','staged_sizes']:
 q=copy.deepcopy(p);q[key]={};reject('inventory '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))
for name,edit in [('wrong-same-binary',lambda q:q.__setitem__('same_binary',True)),('private-env',lambda q:q['variant_environment_by_arm'].__setitem__('ON','0')),('wrong-walk-depth',lambda q:q['case_specs'][7].__setitem__('maximum',16384)),('bad-bool',lambda q:q['case_specs'][1].__setitem__('candidate',1)),('missing-case',lambda q:q['execute_case_indices'].pop())]:
 q=copy.deepcopy(p);edit(q);reject(name,lambda:w.validate_scope(q,H/'not-created',method_only=True))
prior=E/'r392-iq2-feature-wide-model8k';pp=load(prior/'window-plan.json');pr=prior/pp['label'];proof=load(pr/'strong-closure.json')
for n in ['3-historical-warmup.jsonl','0-profile-rebuilt.jsonl']:assert m.sha(pr/n)==proof['artifact_hashes'][n]
base_rows=[json.loads(x)for x in (pr/'3-historical-warmup.jsonl').read_text().splitlines()]
long_plan=load(E/'r463-hc-fixed-surface-model256k/window-plan.json');long_r=E/'r463-hc-fixed-surface-model256k'/long_plan['label'];long_strong=load(long_r/'strong-closure.json');assert m.sha(long_r/'4-profile-control-262144.jsonl')==long_strong['artifact_hashes']['4-profile-control-262144.jsonl'];profile_rows=[json.loads(x)for x in(long_r/'4-profile-control-262144.jsonl').read_text().splitlines()]
tokens=load(R/p['local_inputs']['tokens.json']);reference=load(H/'reference-frontiers.json')
old_test=ast.parse((E/'r421-indexer-query-reuse4-model256k/test-method.py').read_text())
node=next(n for n in ast.walk(old_test)if isinstance(n,ast.FunctionDef)and n.name=='walk_rows')
ns=dict(m=m,p=p,copy=copy,base_rows=base_rows,tokens=tokens,reference=reference)
exec(compile(ast.Module(body=[node],type_ignores=[]),'retained-synthetic-record-builder','exec'),ns);walk_rows=ns['walk_rows']
fields=['Agent_Id','Dispatch_Id','Kernel_Name','Start_Timestamp','End_Timestamp','Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z']
def trace_fixture(depth,candidate):
 out=[]
 def add(name,shape):
  i=len(out)+1;out.append(dict(zip(fields,['1',str(i),name,str(i*10000),str(i*10000+1000),*[str(x)for x in shape]])))
 embed=next(n for n in p['expected_control_2k_counts']if '::EmbedKernel('in n)
 for _ in range(96):add(p['pack_kernel'],[256,1,1,409600,1,1])
 for chunk in range(depth//2048):
  add(embed,[256,1,1,2048*256,1,1])
  for name,count in p['expected_control_2k_counts'].items():
   if name==embed:continue
   for _ in range(count):add(name,[256,1,1,256,1,1])
 for step in range(4):
  add(embed,[256,1,1,256,1,1]);add('CPU-only ordinary AR',[256,1,1,256,1,1])
  for m,count in [(128,12),(512,12),(2560,97),(10240,1)]:
   cu=(12 if m==128 else 12 if m==512 and step>0 else 48 if m==2560 and step>0 else 0)if candidate else 0
   for _ in range(cu):add(p['candidate_kernel'],[32,1,1,m*32,1,1])
   for _ in range(count-cu):add(p['native_kernel'],[32,1,1,m*32,1,1])
 return out

with tempfile.TemporaryDirectory(prefix='CPU-model-method-',dir=H)as temp:
 r=Path(temp)
 for n,path in p['local_inputs'].items():os.link(R/path,r/n)
 (r/'plan.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
 for i,spec in enumerate(m.expected_specs()):
  stem=str(i)+'-'+spec['name']
  if spec['profiled']:
   rows=copy.deepcopy(profile_rows);rows[0]=dict(p['expected_identity'],ctx_start=8192,ctx_max=8192,frontier_count=1,output_limit=4)
   for x in rows:
    if x['event']=='input':x['physical_ids']=tokens[:8192]
    if x['event']=='job':x.update(prompt_tokens=8192,prefill_tokens=8192,cached_tokens=0,output_tokens=4,decode_calls=4,output_ids=reference['points'][3]['native_output_ids'][:4])
    if x['event']=='walk_point':x.update(prompt_tokens=8192,prefill_tokens=8192,cached_tokens=0,output_tokens=4)
   d=r/(stem+'-profile');d.mkdir()
   with (d/'CPU_fixture_kernel_trace.csv').open('w')as f:
    wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(trace_fixture(spec['maximum'],spec['candidate']))
  else:rows=walk_rows()
  for x in rows:
   if x['event']=='kernel_dispatch':
    catalog=copy.deepcopy(load(H/'binding.json')['selected_parent_catalog'])
    if spec['candidate']:catalog['fingerprint']='f0'*8
    for row in catalog['entries']:
     if row['phase']=='decode'and row['name']in ['indexer.q','indexer.k','shared.down']:
      row['dispatch_count']=96 if row['name']=='shared.down'else 24
      row['observed_route_mask']=format((0x1000 if row['name']=='indexer.k'else 0x1004)if spec['candidate']else 4,'016x')
      if spec['candidate']:row['selected_variant']=13
    x['kernel_plan']=catalog
  (r/(stem+'.jsonl')).write_text('\n'.join(json.dumps(x)for x in rows)+'\n')
  actual=c.command_record(r,i,p)
  assert 'LIE_DIAG_Q8_CU_MODE'not in actual['env_delta']
  assert 'LIE_DIAG_OUTPUT_COMPLETE_TILE'not in actual['env_delta']
  (r/(stem+'-command.json')).write_text(json.dumps(actual))
  (r/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None)))
  (r/(stem+'.log')).write_text('LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0\n')
  with (r/(stem+'.log')).open('a') as f:f.write('LIE_HC_UP_PANEL_MODEL '+'{"state": "ready", "consumer": "panel", "slots": 96, "pack_calls": 96, "mirror_bytes": 629145600, "preparation_time_valid": true, "preparation_ns": 1, "future_session_bytes": 1, "reserve_bytes": 1, "observed_available_bytes": 1, "deferred_scratch_bytes": 0}'+'\n')
  (r/(stem+'-storage.json')).write_bytes((r/'created-storage.json').read_bytes());image=c.prepare_images(r,i,p);targets=[]
  for role in ['parent','candidate']:
   raw=(image/('expected-'+role+'.hsaco')).read_bytes();(image/('loaded-'+role+'-storage.hsaco')).write_bytes(raw);targets.append(dict(name=role,expected_prefix_bytes=len(raw),loaded_storage_bytes=len(raw)))
  (image/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=36,targets=targets)))
 stale=module('retained_R699_stale_case',E/'r699-ssm-group8-model8k/core-case.py')
 for index in [0,1]:
  f=r/(str(index)+'-'+p['cases'][index]+'-command.json');raw=f.read_bytes()
  f.write_text(json.dumps(stale.command_record(r,index,p)))
  reject('actual saved R699 stale selector '+str(index),lambda:m.command(r,index,p))
  f.write_bytes(raw)
 result=m.check(r,m.sha(r/'plan.json'));assert result['passed']and result['actual_original_model_frontiers']==770
 assert [x['depth']for x in result['profile_ledgers']]==p['profile_depths']
 assert all(x['PP_delta_percent']==x['AR_delta_percent']==0 for x in result['points'])
 for i in range(8):
  stem=str(i)+'-'+p['cases'][i];f=r/(stem+'-command.json');raw=f.read_bytes();v=json.loads(raw)
  for label,edit in [('false-same-binary-record',lambda q:q.__setitem__('same_binary',True)),('wrong-selector',lambda q:q['env_delta'].__setitem__('LIE_DIAG_Q8_CU_MODE','0'if q['candidate']else'1')),('binary',lambda q:q['argv'].__setitem__(0,str(r/'wrong-binary'))),('cache',lambda q:q['argv'].__setitem__(q['argv'].index('--kv-cache-ram-mb')+1,'4096')),('chunk',lambda q:q['argv'].__setitem__(q['argv'].index('--prefill-chunk')+1,'4096')),('MTP',lambda q:q['argv'].append('--mtp')),('force-indexer',lambda q:q['env_delta'].__setitem__('LIE_DIAG_INDEXER_FLOAT_CARRY','0')),('force-IQ2',lambda q:q['env_delta'].__setitem__('LIE_DIAG_IQ2_FEATURE_WIDE','1'))]:
   q=copy.deepcopy(v);edit(q);f.write_text(json.dumps(q));reject(stem+' '+label,lambda:m.command(r,i,p))
  f.write_bytes(raw)
 # Full final-frontier data are tested; do not silently inspect only first rows.
 for i in [2,3]:
  stem=str(i)+'-'+p['cases'][i];f=r/(stem+'.jsonl');raw=f.read_bytes();rows=[json.loads(x)for x in raw.splitlines()]
  for label,edit in [('last-physical-input',lambda q:[x for x in q if x['event']=='input'][-1]['physical_ids'].__setitem__(0,-1)),('last-output',lambda q:[x for x in q if x['event']=='job'][-1]['output_ids'].__setitem__(0,-1)),('zero-PP',lambda q:[x for x in q if x['event']=='walk_point'][-1].__setitem__('prefill_ns',0)),('MTP-count',lambda q:[x for x in q if x['event']=='job'][-1].__setitem__('mtp_accepted_tokens',1))]:
   q=copy.deepcopy(rows);edit(q);f.write_text('\n'.join(json.dumps(x)for x in q)+'\n');reject(stem+' '+label,lambda:m.check_case(r,i,p))
  f.write_bytes(raw)
 for index in [1]:
  stem=str(index)+'-'+p['cases'][index];f=r/(stem+'-profile/CPU_fixture_kernel_trace.csv');raw=f.read_bytes();good=trace_fixture(p['case_specs'][index]['maximum'],True)
  for label,edit in [('last-native-fallback',lambda q:next(x for x in reversed(q)if x['Kernel_Name']==p['candidate_kernel']).__setitem__('Kernel_Name',p['native_kernel'])),('wrong-grid',lambda q:next(x for x in q if x['Kernel_Name']==p['candidate_kernel']).__setitem__('Grid_Size_X','2560')),('wrong-block',lambda q:next(x for x in q if x['Kernel_Name']==p['candidate_kernel']).__setitem__('Workgroup_Size_X','128')),('bad-span',lambda q:q[2].__setitem__('End_Timestamp',q[2]['Start_Timestamp'])),('duplicate-dispatch',lambda q:q[2].__setitem__('Dispatch_Id',q[1]['Dispatch_Id'])),('target-in-prefill',lambda q:q[98].__setitem__('Kernel_Name',p['candidate_kernel']))]:
   q=copy.deepcopy(good);edit(q)
   with f.open('w')as stream:wr=csv.DictWriter(stream,fieldnames=fields);wr.writeheader();wr.writerows(q)
   reject(stem+' '+label,lambda:m.profile_check(r,index,p))
  f.write_bytes(raw)
 # Host admission is distinct from GPU execution; both are required.
 for index in [0,1,2,3]:
  stem=str(index)+'-'+p['cases'][index];f=r/(stem+'.jsonl');raw=f.read_bytes();rows=[json.loads(x)for x in raw.splitlines()]
  for label,edit in [
   ('missing-catalog',lambda q:q.__setitem__(slice(None),[x for x in q if x['event']!='kernel_dispatch'])),
   ('wrong-storage',lambda q:next(e for x in q if x['event']=='kernel_dispatch'for e in x['kernel_plan']['entries']if e['phase']=='decode'and e['name']=='indexer.k').__setitem__('storage_type',1)),
   ('CU-in-prefill',lambda q:next(e for x in q if x['event']=='kernel_dispatch'for e in x['kernel_plan']['entries']if e['phase']=='prefill'and e['name']=='indexer.q').__setitem__('observed_route_mask','0000000000001000')),
   ('no-graph-route',lambda q:next(e for x in q if x['event']=='kernel_dispatch'for e in x['kernel_plan']['entries']if e['phase']=='decode'and e['name']=='indexer.q').__setitem__('observed_route_mask','0000000000000000')),
   ('no-host-body',lambda q:next(e for x in q if x['event']=='kernel_dispatch'for e in x['kernel_plan']['entries']if e['phase']=='decode'and e['name']=='shared.down').__setitem__('dispatch_count',0)),
   ('unqualified-large-K',lambda q:next(e for x in q if x['event']=='kernel_dispatch'for e in x['kernel_plan']['entries']if e['phase']=='decode'and e['k']==6144).__setitem__('observed_route_mask','0000000000001000'))]:
   q=copy.deepcopy(rows);edit(q);f.write_text('\n'.join(json.dumps(x)for x in q)+'\n');reject(stem+' '+label,lambda:m.storage_images(r,index,p))
  f.write_bytes(raw)
 # Missing later replays and an eager graph-only switch cannot be laundered
 # into the same aggregate count or a successful host plan.
 f=r/('1-'+p['cases'][1]+'-profile/CPU_fixture_kernel_trace.csv');raw=f.read_bytes()
 good=trace_fixture(8192,True)
 for label,edit in [
  ('missing-last-replay',lambda q:q.__delitem__(-1)),
  ('unqualified-M10240-CU',lambda q:next(x for x in q if x['Kernel_Name']==p['native_kernel']and x['Grid_Size_X']==str(10240*32)).__setitem__('Kernel_Name',p['candidate_kernel'])),
  ('missing-eager-key-CU',lambda q:next(x for x in q if x['Kernel_Name']==p['candidate_kernel']and x['Grid_Size_X']==str(128*32)).__setitem__('Kernel_Name',p['native_kernel']))]:
  q=copy.deepcopy(good);edit(q)
  with f.open('w')as stream:wr=csv.DictWriter(stream,fieldnames=fields);wr.writeheader();wr.writerows(q)
  reject(label,lambda:m.profile_check(r,1,p))
 f.write_bytes(raw)
 image=r/'3-candidate-warmup-images/loaded-candidate-storage.hsaco';raw=image.read_bytes();image.write_bytes(bytes([raw[0]^1])+raw[1:]);reject('wrong-complete-loaded-module',lambda:m.storage_images(r,3,p));image.write_bytes(raw)
 altered=copy.deepcopy(result['profiles'][1]);altered['chunks'][0]['normalized_all_kernel_geometry'][0][-1]+=1
 reject('unrelated-geometry-ledger',lambda:m.timing_ledger(result['profiles'][0],altered,p))
 for name in ['target_ns','prefill']:
  q=copy.deepcopy(result['profiles'][1])
  if name=='target_ns':q[name]+=1
  else:q[name]['span_ns']+=1
  reject('signed-ledger '+name,lambda:m.timing_ledger(result['profiles'][0],q,p))
 # Stream the actual binary archive once; malformed archive tests remain small.
 archive=r/'stage.tar'
 with tarfile.open(archive,'w',dereference=True)as tar:
  for n in p['local_inputs']:tar.add(r/n,arcname=n,recursive=False)
 dest=r/'roundtrip';dest.mkdir();stdin=w.sys.stdin
 with archive.open('rb')as f:
  w.sys.stdin=types.SimpleNamespace(buffer=f);w.stage_bundle(dest,p)
 w.sys.stdin=stdin
 assert all(m.sha(dest/n)==want for n,want in p['staged_sha256'].items())
 for defect in ['missing','duplicate','unknown','traversal','symlink','hardlink','zero','size','hash']:
  buf=io.BytesIO()
  with tarfile.open(fileobj=buf,mode='w')as tar:
   n='binding.json';data=(r/n).read_bytes()
   if defect!='missing':
    entry=tarfile.TarInfo('../escape'if defect=='traversal'else'unknown'if defect=='unknown'else n);entry.size=len(data)
    if defect in ['symlink','hardlink']:entry.type=tarfile.SYMTYPE if defect=='symlink'else tarfile.LNKTYPE;entry.linkname='/etc/passwd';entry.size=0
    if defect=='zero':entry.size=0;data=b''
    if defect=='size':entry.size=1;data=b'x'
    if defect=='hash':data=bytes([data[0]^1])+data[1:]
    tar.addfile(entry,io.BytesIO(data)if entry.isfile()else None)
    if defect=='duplicate':tar.add(r/n,arcname=n,recursive=False)
  buf.seek(0);dest=r/defect;dest.mkdir();w.sys.stdin=types.SimpleNamespace(buffer=buf);reject('archive '+defect,lambda:w.stage_bundle(dest,p));w.sys.stdin=stdin
 # Preflight exact identities and child nonzero status; no model is opened.
 preflights=[]
 # This host has no compatible .157 runtime. Exercise the strict identity
 # reader here;the unchanged keeper/main performs both actual masked calls
 # remotely before admission and fails closed on any nonzero exit/KFD client.
 for n in ['qwen-control','qwen-candidate']:
  info=copy.deepcopy(p['expected_build_info'][n]);w.validate_preflight(info,p,n)
  preflights.append(dict(binary=n,actual_exit_code=None,simulated_identity_validation=True,actual_remote_preflight_required=True))
  wrong=copy.deepcopy(info);wrong['mode']='mtp';reject('preflight '+n,lambda:w.validate_preflight(wrong,p,n))
 dummy=r/'dummy';dummy.mkdir();(dummy/'plan.json').write_text(json.dumps(p))
 for role in ['parent','candidate']:os.link(r/('expected-'+role+'.hsaco'),dummy/('expected-'+role+'.hsaco'))
 f=dummy/'qwen-control';f.write_text('#!'+__import__('sys').executable+'\nraise SystemExit(7)\n');f.chmod(0o500)
 child=subprocess.run([__import__('sys').executable,'-B',str(H/'core-case.py'),str(dummy),'2'],capture_output=True,timeout=15)
 assert child.returncode==7 and load(dummy/'2-control-warmup-exit.json')['model_exit_code']==7
out=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,explicitly_synthetic_records_and_traces=True,plan_sha256=m.sha(H/'method-draft.json'),negative_controls=negative,staged_files=14,complete_archive_roundtrip=True,masked_executable_preflights=preflights,local_HIP_preflight_executed=False,remote_masked_preflight_required=True,unchanged_owned_helpers=sorted(owned),owned_helpers_and_main_flow_preserved=True,declared_review_deadline_enforced=True,actual_nonzero_child_exit_preserved=True,unchanged_walk_and_complete_output_helpers=True,all_declared_frontiers_and_complete_output_arrays_exercised=True,wrong_final_chunk_dispatch_refused=True,full_image_storage_refused=True,source_sha256={f.name:m.sha(f)for f in H.glob('*.py')if f.name not in ['freeze-plan.py','test-freeze.py']})
with(H/'method-checks.json').open('x')as f:f.write(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,synthetic=True,refusals=len(negative),unchanged_owner_helpers=24,full8case_oracle_checked=True)))
