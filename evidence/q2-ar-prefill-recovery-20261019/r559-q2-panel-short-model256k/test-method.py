# SPDX-License-Identifier: MIT
"""CPU-only rejecting model records/traces; never model inference evidence."""
import ast,copy,csv,hashlib,importlib.util,io,json,os,shutil,subprocess,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;OLD=E/'r555-q2-panel-model256k'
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
owned=set(a)-{'expected_specs','validate_scope','observe'}
assert len(owned)==23 and all(a[n]==b[n]for n in owned)
assert a['main']==b['main']and a['stage_bundle']==b['stage_bundle']
assert (H/'walk-review.py').read_bytes()==(OLD/'walk-review.py').read_bytes()
assert m.expected_specs()==w.expected_specs()==p['case_specs']
assert p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']
assert p['local_inputs']['qwen-control']==p['local_inputs']['qwen-candidate']
assert p['same_binary']is True and p['same_executable_path']is True and p['candidate_is_normal_default']is False
assert p['selector']=='LIE_DIAG_Q2_WEIGHT_PANEL'
w.validate_scope(p,H/'not-created',method_only=True)
reject('draft cannot admit',lambda:w.validate_scope(p,H/'not-created'))
node=next(x for x in ast.parse((H/'window-runner.py').read_text()).body if isinstance(x,ast.FunctionDef)and x.name=='validate_scope')
fixed=ast.literal_eval(next(x.value for x in node.body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in x.targets)))
for key in fixed:
 q=copy.deepcopy(p);q[key]=None;reject('scope '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))
for key in ['local_inputs','staged_sha256','staged_sizes']:
 q=copy.deepcopy(p);q[key]={};reject('inventory '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))
for name,edit in [('false-same-binary',lambda q:q.__setitem__('same_binary',False)),('private-env',lambda q:q['variant_environment_by_arm'].__setitem__('ON','0')),('wrong-walk-depth',lambda q:q['case_specs'][7].__setitem__('maximum',8192)),('bad-bool',lambda q:q['case_specs'][1].__setitem__('candidate',1)),('missing-case',lambda q:q['execute_case_indices'].pop())]:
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
 if candidate:
  for _ in range(48):add(p['kernel_names']['pack'],[256,1,1,2621440,1,1])
 for chunk in range(depth//2048):
  add('CPU::EmbedKernel(',[256,1,1,2048*256,1,1])
  add('CPU-only unchanged prefill',[256,1,1,256,1,1])
  for layer in range(48):add(p['kernel_names']['candidate'if candidate and chunk<4 else'parent'],[256,1,1,5120,100+layer,1])
 add('CPU::EmbedKernel(',[256,1,1,256,1,1]);add('CPU-only ordinary AR',[256,1,1,256,1,1])
 return out


with tempfile.TemporaryDirectory(prefix='CPU-model-method-',dir=H)as temp:
 r=Path(temp)
 for n,path in p['local_inputs'].items():os.link(R/path,r/n)
 (r/'plan.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
 for i,spec in enumerate(m.expected_specs()):
  stem=str(i)+'-'+spec['name']
  if spec['profiled']:
   rows=copy.deepcopy(profile_rows);rows[0]=dict(p['expected_identity'],ctx_start=262144,ctx_max=262144,frontier_count=1,output_limit=1)
   d=r/(stem+'-profile');d.mkdir()
   with (d/'CPU_fixture_kernel_trace.csv').open('w')as f:
    wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(trace_fixture(spec['maximum'],spec['candidate']))
  else:rows=walk_rows()
  (r/(stem+'.jsonl')).write_text('\n'.join(json.dumps(x)for x in rows)+'\n')
  (r/(stem+'-command.json')).write_text(json.dumps(c.command_record(r,i,p)))
  (r/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None)))
  panel=dict(state='ready',consumer='short-prefill',slots=48,pack_calls=48,mirror_bytes=p['mirror_bytes'],preparation_time_valid=True,preparation_ns=1000000,future_session_bytes=1024,deferred_scratch_bytes=2048,reserve_bytes=4096,observed_available_bytes=p['mirror_bytes']+8192)if spec['candidate']else dict(state='native',reason='disabled')
  (r/(stem+'.log')).write_text('LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0\n'+'LIE_Q2_PANEL_MODEL '+json.dumps(panel)+'\n')
  (r/(stem+'-storage.json')).write_bytes((r/'created-storage.json').read_bytes());image=c.prepare_images(r,i,p);targets=[]
  for role in ['parent','candidate']:
   raw=(image/('expected-'+role+'.hsaco')).read_bytes();(image/('loaded-'+role+'-storage.hsaco')).write_bytes(raw);targets.append(dict(name=role,expected_prefix_bytes=len(raw),loaded_storage_bytes=len(raw)))
  (image/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=36,targets=targets)))
 result=m.check(r,m.sha(r/'plan.json'));assert result['passed']and result['actual_original_model_frontiers']==770
 assert all(x['PP_delta_percent']==x['AR_delta_percent']==0 for x in result['points'])
 for i in range(8):
  stem=str(i)+'-'+p['cases'][i];f=r/(stem+'-command.json');raw=f.read_bytes();v=json.loads(raw)
  for label,edit in [('false-same-binary-record',lambda q:q.__setitem__('same_binary',False)),('wrong-selector',lambda q:q['env_delta'].__setitem__('LIE_DIAG_INDEXER_QUERY_REUSE8','0'if p['case_specs'][i]['candidate']else'1')),('wrong-panel-override',lambda q:q['env_delta'].__setitem__(p['selector'],'1'if p['case_specs'][i]['candidate']else'short-prefill')),('binary',lambda q:q['argv'].__setitem__(0,str(r/'wrong-binary'))),('cache',lambda q:q['argv'].__setitem__(q['argv'].index('--kv-cache-ram-mb')+1,'4096')),('chunk',lambda q:q['argv'].__setitem__(q['argv'].index('--prefill-chunk')+1,'4096')),('MTP',lambda q:q['argv'].append('--mtp')),('force-indexer',lambda q:q['env_delta'].__setitem__('LIE_DIAG_INDEXER_FLOAT_CARRY','0')),('force-IQ2',lambda q:q['env_delta'].__setitem__('LIE_DIAG_IQ2_FEATURE_WIDE','1'))]:
   q=copy.deepcopy(v);edit(q);f.write_text(json.dumps(q));reject(stem+' '+label,lambda:m.command(r,i,p))
  f.write_bytes(raw)
 # Full final-frontier data are tested; do not silently inspect only first rows.
 for i in [2,3]:
  stem=str(i)+'-'+p['cases'][i];f=r/(stem+'.jsonl');raw=f.read_bytes();rows=[json.loads(x)for x in raw.splitlines()]
  for label,edit in [('last-physical-input',lambda q:[x for x in q if x['event']=='input'][-1]['physical_ids'].__setitem__(0,-1)),('last-output',lambda q:[x for x in q if x['event']=='job'][-1]['output_ids'].__setitem__(0,-1)),('zero-PP',lambda q:[x for x in q if x['event']=='walk_point'][-1].__setitem__('prefill_ns',0)),('MTP-count',lambda q:[x for x in q if x['event']=='job'][-1].__setitem__('mtp_accepted_tokens',1))]:
   q=copy.deepcopy(rows);edit(q);f.write_text('\n'.join(json.dumps(x)for x in q)+'\n');reject(stem+' '+label,lambda:m.check_case(r,i,p))
  f.write_bytes(raw)
 for index in [1]:
  stem=str(index)+'-'+p['cases'][index];f=r/(stem+'-profile/CPU_fixture_kernel_trace.csv');raw=f.read_bytes();good=trace_fixture(262144,True)
  defects=[
   ('missing-one-pack',lambda q:q.pop(0)),
   ('pack-wrong-grid',lambda q:q[0].__setitem__('Grid_Size_X','256')),
   ('pack-wrong-block',lambda q:q[0].__setitem__('Workgroup_Size_X','128')),
   ('missing-panel-at8K',lambda q:next(x for x in reversed(q)if x['Kernel_Name']==p['kernel_names']['candidate']).__setitem__('Kernel_Name',p['kernel_names']['parent'])),
   ('late-panel-at10K',lambda q:next(x for x in q if x['Kernel_Name']==p['kernel_names']['parent']).__setitem__('Kernel_Name',p['kernel_names']['candidate'])),
   ('wrong-consumer-grid',lambda q:next(x for x in q if x['Kernel_Name']==p['kernel_names']['candidate']).__setitem__('Grid_Size_X','256')),
   ('wrong-consumer-block',lambda q:next(x for x in q if x['Kernel_Name']==p['kernel_names']['candidate']).__setitem__('Workgroup_Size_X','128')),
   ('bad-span',lambda q:q[2].__setitem__('End_Timestamp',q[2]['Start_Timestamp'])),
   ('duplicate-dispatch',lambda q:q[2].__setitem__('Dispatch_Id',q[1]['Dispatch_Id'])),
   ('panel-in-decode',lambda q:q[-1].__setitem__('Kernel_Name',p['kernel_names']['candidate'])),
   ('repack-in-prefill',lambda q:next(x for x in reversed(q)if x['Kernel_Name']==p['kernel_names']['candidate']).__setitem__('Kernel_Name',p['kernel_names']['pack']))]
  for label,edit in defects:
   q=copy.deepcopy(good);edit(q)
   with f.open('w')as stream:wr=csv.DictWriter(stream,fieldnames=fields);wr.writeheader();wr.writerows(q)
   reject(stem+' '+label,lambda:m.profile_check(r,index,p))
  f.write_bytes(raw)
  log=r/(stem+'.log');original=log.read_bytes()
  for label,edit in [
    ('full-instead-of-short-consumer',lambda q:q.__setitem__('consumer','panel')),
    ('fallback-instead-of-ready',lambda q:q.__setitem__('state','native')),
    ('only47packs',lambda q:q.__setitem__('pack_calls',47)),
    ('missing-layer',lambda q:q.__setitem__('slots',47)),
    ('unbudgeted-byte',lambda q:q.__setitem__('mirror_bytes',p['mirror_bytes']-1)),
    ('invalid-preparation-time',lambda q:q.__setitem__('preparation_time_valid',False)),
    ('memory-overcommit',lambda q:q.__setitem__('observed_available_bytes',1))]:
   lines=original.decode().splitlines();rec=json.loads(lines[1].removeprefix('LIE_Q2_PANEL_MODEL '));edit(rec)
   log.write_text(lines[0]+'\nLIE_Q2_PANEL_MODEL '+json.dumps(rec)+'\n');reject(label,lambda:m.storage_images(r,index,p))
  log.write_bytes(original)
  log.write_bytes(original+original);reject('repeated-model-preparation',lambda:m.storage_images(r,index,p));log.write_bytes(original)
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
 for n in ['qwen-control','qwen-candidate']:
  call=subprocess.run([str(r/n),'--suite','core','--build-info'],capture_output=True,timeout=20)
  assert call.returncode==0;w.validate_preflight(json.loads(call.stdout),p,n);preflights.append(dict(binary=n,actual_exit_code=0))
  wrong=json.loads(call.stdout);wrong['mode']='mtp';reject('preflight '+n,lambda:w.validate_preflight(wrong,p,n))
 dummy=r/'dummy';dummy.mkdir();(dummy/'plan.json').write_text(json.dumps(p))
 for role in ['parent','candidate']:os.link(r/('expected-'+role+'.hsaco'),dummy/('expected-'+role+'.hsaco'))
 f=dummy/'qwen-candidate';f.write_text('#!'+__import__('sys').executable+'\nraise SystemExit(7)\n');f.chmod(0o500)
 child=subprocess.run([__import__('sys').executable,'-B',str(H/'core-case.py'),str(dummy),'2'],capture_output=True,timeout=15)
 assert child.returncode==7 and load(dummy/'2-control-warmup-exit.json')['model_exit_code']==7
out=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,explicitly_synthetic_records_and_traces=True,plan_sha256=m.sha(H/'method-draft.json'),negative_controls=negative,staged_files=14,complete_archive_roundtrip=True,masked_executable_preflights=preflights,unchanged_owned_helpers=sorted(owned),owned_helpers_and_main_flow_preserved=True,actual_nonzero_child_exit_preserved=True,unchanged_walk_and_complete_output_helpers=True,all128frontiers_and_complete_output_arrays_exercised=True,short_policy_8K_boundary_and_late_native_verified=True,one_time_pack_and_model_memory_oracles_exercised=True,full_image_storage_refused=True,source_sha256={f.name:m.sha(f)for f in H.glob('*.py')if f.name not in ['freeze-plan.py','test-freeze.py']})
with(H/'method-checks.json').open('x')as f:f.write(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,synthetic=True,refusals=len(negative),unchanged_owner_helpers=23,full8case_oracle_checked=True)))
