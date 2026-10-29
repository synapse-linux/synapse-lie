# SPDX-License-Identifier: MIT
"""CPU-only three-state scope/trace/output refusal tests;no model forward."""
import ast,copy,csv,hashlib,importlib.util,io,json,os,subprocess,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;OLD=E/'r555-q2-panel-model256k'
load=lambda p:json.loads(Path(p).read_text())
def module(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=module('three_state_review',H/'review.py');c=module('case',H/'core-case.py');w=module('keeper',H/'window-runner.py');p=load(H/'method-draft.json');negative=[]
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
def reject(name,f):
 try:f()
 except(AssertionError,RuntimeError,ValueError,KeyError,IndexError,TypeError):negative.append(name)
 else:raise AssertionError('accepted '+name)
def functions(path):return {n.name:ast.dump(n)for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
a,b=functions(OLD/'window-runner.py'),functions(H/'window-runner.py');owned=set(a)-{'expected_specs','validate_scope','observe'}
assert len(owned)==23 and all(a[n]==b[n]for n in owned)and a['main']==b['main']and a['stage_bundle']==b['stage_bundle']
assert(H/'walk-review.py').read_bytes()==(OLD/'walk-review.py').read_bytes()
assert m.expected_specs()==w.expected_specs()==p['case_specs']and len(p['cases'])==24
assert p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']
assert p['local_inputs']['qwen-control']==p['local_inputs']['qwen-candidate']
w.validate_scope(p,H/'not-created',method_only=True);reject('draft cannot admit',lambda:w.validate_scope(p,H/'not-created'))
node=next(n for n in ast.parse((H/'window-runner.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope');fixed=ast.literal_eval(next(n.value for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets)))
for key in fixed:
 q=copy.deepcopy(p);q[key]=None;reject('scope '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))
for key in ['local_inputs','staged_sha256','staged_sizes']:
 q=copy.deepcopy(p);q[key]={};reject('inventory '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))
for label,edit in [('missing-mode',lambda q:q['mode_environment'].pop('resident-native')),('wrong-resident-control',lambda q:q['mode_environment'].__setitem__('resident-native','1')),('lower-capacity',lambda q:q.__setitem__('context',8192)),('missing-last-case',lambda q:q['execute_case_indices'].pop()),('wrong-mode-type',lambda q:q['case_specs'][1].__setitem__('resident',1))]:
 q=copy.deepcopy(p);edit(q);reject(label,lambda:w.validate_scope(q,H/'not-created',method_only=True))
# Reuse the unchanged full-frontier CPU record generator and its qualified seed.
prior=E/'r392-iq2-feature-wide-model8k';pp=load(prior/'window-plan.json');pr=prior/pp['label'];proof=load(pr/'strong-closure.json');assert m.sha(pr/'3-historical-warmup.jsonl')==proof['artifact_hashes']['3-historical-warmup.jsonl']
base_rows=[json.loads(x)for x in(pr/'3-historical-warmup.jsonl').read_text().splitlines()]
tokens=load(R/p['local_inputs']['tokens.json']);reference=load(H/'reference-frontiers.json')
source=(E/'r421-indexer-query-reuse4-model256k/test-method.py').read_text();node=next(n for n in ast.walk(ast.parse(source))if isinstance(n,ast.FunctionDef)and n.name=='walk_rows')
ns=dict(m=m,p=p,copy=copy,base_rows=base_rows,tokens=tokens,reference=reference);exec(compile(ast.Module(body=[node],type_ignores=[]),'retained-CPU-record-builder','exec'),ns);walk_rows=ns['walk_rows']
fields=['Agent_Id','Dispatch_Id','Kernel_Name','Start_Timestamp','End_Timestamp','Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z']
def trace_fixture(mode):
 rows=[]
 def add(name,shape):
  i=len(rows)+1;rows.append(dict(zip(fields,['1',str(i),name,str(i*10000),str(i*10000+1000),*[str(x)for x in shape]])))
 if mode!='baseline':
  for _ in range(48):add(p['kernel_names']['pack'],[256,1,1,2621440,1,1])
 for _ in range(4):
  add('CPU::EmbedKernel(',[256,1,1,2048*256,1,1]);add('CPU-only unchanged prefill',[256,1,1,256,1,1])
  for layer in range(48):add(p['kernel_names']['candidate'if mode=='resident-panel'else'parent'],[256,1,1,5120,100+layer,1])
 add('CPU::EmbedKernel(',[256,1,1,256,1,1]);add('CPU-only ordinary AR',[256,1,1,256,1,1]);return rows
def profile_rows():
 rows=walk_rows();result=[dict(p['expected_identity'],ctx_start=8192,ctx_max=8192,frontier_count=1,output_limit=1)]+[copy.deepcopy(x)for x in rows if x['event']=='core_ready']
 for kind in ['input','job','sample','walk_point']:
  value=copy.deepcopy([x for x in rows if x['event']==kind][-1])
  if kind in ['job','walk_point']:value.update(prompt_tokens=8192,prefill_tokens=8192,cached_tokens=0,output_tokens=1)
  if kind=='job':value.update(output_ids=reference['points'][-1]['native_output_ids'][:1],decode_calls=1,checkpoint_restore_ns=0)
  result.append(value)
 result.extend(copy.deepcopy(x)for x in rows if x['event']=='kernel_dispatch');result.append(dict(event='complete',exit_code=0));return result
with tempfile.TemporaryDirectory(prefix='CPU-three-state-',dir=H)as temp:
 r=Path(temp)
 for n,path in p['local_inputs'].items():os.link(R/path,r/n)
 (r/'plan.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
 for i,s in enumerate(m.expected_specs()):
  stem=str(i)+'-'+s['name'];rows=profile_rows()if s['profiled']else walk_rows()
  if s['profiled']:
   path=r/(stem+'-profile');path.mkdir()
   with(path/'CPU_fixture_kernel_trace.csv').open('w')as f:wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(trace_fixture(s['mode']))
  (r/(stem+'.jsonl')).write_text('\n'.join(json.dumps(x)for x in rows)+'\n');(r/(stem+'-command.json')).write_text(json.dumps(c.command_record(r,i,p)))
  (r/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None)))
  panel=dict(state='ready',consumer='panel'if s['candidate']else'native',slots=48,pack_calls=48,mirror_bytes=p['mirror_bytes'],preparation_time_valid=True,preparation_ns=1000000,future_session_bytes=1024,deferred_scratch_bytes=2048,reserve_bytes=4096,observed_available_bytes=p['mirror_bytes']+8192)if s['resident']else dict(state='native',reason='disabled')
  (r/(stem+'.log')).write_text('LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0\nLIE_Q2_PANEL_MODEL '+json.dumps(panel)+'\n')
  (r/(stem+'-storage.json')).write_bytes((r/'created-storage.json').read_bytes());image=c.prepare_images(r,i,p);targets=[]
  for role in ['parent','candidate']:
   raw=(image/('expected-'+role+'.hsaco')).read_bytes();(image/('loaded-'+role+'-storage.hsaco')).write_bytes(raw);targets.append(dict(name=role,expected_prefix_bytes=len(raw),loaded_storage_bytes=len(raw)))
  (image/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=37,targets=targets)))
 result=m.check(r,m.sha(r/'plan.json'));assert result['passed']and result['actual_original_model_frontiers']==87
 assert all(all(z['PP_delta_percent']==z['AR_delta_percent']==0 for z in row['comparisons'].values())for row in result['points'])
 for i,s in enumerate(m.expected_specs()):
  stem=str(i)+'-'+s['name'];f=r/(stem+'-command.json');raw=f.read_bytes();value=json.loads(raw)
  for label,edit in [('wrong-mode-record',lambda q:q.__setitem__('residency_mode','wrong')),('wrong-selector',lambda q:q['env_delta'].__setitem__(p['selector'],'1'if s['mode']!='resident-panel'else'prepared-native')),('wrong-chunk',lambda q:q['argv'].__setitem__(q['argv'].index('--prefill-chunk')+1,'1024')),('wrong-cache',lambda q:q['argv'].__setitem__(q['argv'].index('--kv-cache-ram-mb')+1,'4096')),('MTP',lambda q:q['argv'].append('--mtp')),('false-binary',lambda q:q.__setitem__('same_binary',False))]:
   q=copy.deepcopy(value);edit(q);f.write_text(json.dumps(q));reject(stem+' '+label,lambda:m.command(r,i,p))
  f.write_bytes(raw)
 for i in [1,2]:
  stem=str(i)+'-'+p['cases'][i];f=r/(stem+'-profile/CPU_fixture_kernel_trace.csv');raw=f.read_bytes();good=trace_fixture(p['case_specs'][i]['mode'])
  defects=[('missing-pack',lambda q:q.pop(0)),('wrong-pack-grid',lambda q:q[0].__setitem__('Grid_Size_X','256')),('wrong-consumer',lambda q:next(x for x in q if x['Kernel_Name']==p['kernel_names']['candidate'if i==2 else'parent']).__setitem__('Kernel_Name',p['kernel_names']['parent'if i==2 else'candidate'])),('pack-in-decode',lambda q:q[-1].__setitem__('Kernel_Name',p['kernel_names']['pack'])),('bad-consumer-grid',lambda q:next(x for x in q if x['Kernel_Name']==p['kernel_names']['candidate'if i==2 else'parent']).__setitem__('Grid_Size_X','256')),('duplicate-dispatch',lambda q:q[2].__setitem__('Dispatch_Id',q[1]['Dispatch_Id'])),('bad-span',lambda q:q[2].__setitem__('End_Timestamp',q[2]['Start_Timestamp']))]
  for label,edit in defects:
   q=copy.deepcopy(good);edit(q)
   with f.open('w')as stream:wr=csv.DictWriter(stream,fieldnames=fields);wr.writeheader();wr.writerows(q)
   reject(stem+' '+label,lambda:m.profile_check(r,i,p))
  f.write_bytes(raw)
  log=r/(stem+'.log');oldlog=log.read_bytes()
  for label,edit in [('wrong-consumer-tag',lambda q:q.__setitem__('consumer','native'if i==2 else'panel')),('only47packs',lambda q:q.__setitem__('pack_calls',47)),('wrong-mirror-bytes',lambda q:q.__setitem__('mirror_bytes',1)),('zero-preparation',lambda q:q.__setitem__('preparation_ns',0)),('overcommit',lambda q:q.__setitem__('observed_available_bytes',1))]:
   lines=oldlog.decode().splitlines();q=json.loads(lines[1].removeprefix('LIE_Q2_PANEL_MODEL '));edit(q);log.write_text(lines[0]+'\nLIE_Q2_PANEL_MODEL '+json.dumps(q)+'\n');reject(stem+' '+label,lambda:m.storage_images(r,i,p))
  log.write_bytes(oldlog)
 for i in [3,4,5,23]:
  stem=str(i)+'-'+p['cases'][i];f=r/(stem+'.jsonl');raw=f.read_bytes();rows=[json.loads(x)for x in raw.splitlines()]
  for label,edit in [('last-physical-ID',lambda q:[x for x in q if x['event']=='input'][-1]['physical_ids'].__setitem__(0,-1)),('last-output-ID',lambda q:[x for x in q if x['event']=='job'][-1]['output_ids'].__setitem__(0,-1)),('zero-PP',lambda q:[x for x in q if x['event']=='walk_point'][-1].__setitem__('prefill_ns',0)),('MTP-count',lambda q:[x for x in q if x['event']=='job'][-1].__setitem__('mtp_accepted_tokens',1))]:
   q=copy.deepcopy(rows);edit(q);f.write_text('\n'.join(json.dumps(x)for x in q)+'\n');reject(stem+' '+label,lambda:m.check_case(r,i,p))
  f.write_bytes(raw)
 image=r/'4-resident-native-warmup-images/loaded-candidate-storage.hsaco';raw=image.read_bytes();image.write_bytes(bytes([raw[0]^1])+raw[1:]);reject('resident-native wrong full panel image',lambda:m.storage_images(r,4,p));image.write_bytes(raw)
 # Exact inherited archive/child-exit tests;GPU remains masked for real build-info.
 archive=r/'stage.tar'
 with tarfile.open(archive,'w',dereference=True)as tar:
  for n in p['local_inputs']:tar.add(r/n,arcname=n,recursive=False)
 dest=r/'roundtrip';dest.mkdir();stdin=w.sys.stdin
 with archive.open('rb')as stream:w.sys.stdin=types.SimpleNamespace(buffer=stream);w.stage_bundle(dest,p)
 w.sys.stdin=stdin;assert all(m.sha(dest/n)==want for n,want in p['staged_sha256'].items())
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
 preflights=[]
 for n in ['qwen-control','qwen-candidate']:
  call=subprocess.run([str(r/n),'--suite','core','--build-info'],capture_output=True,timeout=20);assert call.returncode==0;w.validate_preflight(json.loads(call.stdout),p,n);preflights.append(dict(binary=n,actual_exit_code=0))
 dummy=r/'dummy';dummy.mkdir();(dummy/'plan.json').write_text(json.dumps(p))
 for role in ['parent','candidate']:os.link(r/('expected-'+role+'.hsaco'),dummy/('expected-'+role+'.hsaco'))
 f=dummy/'qwen-candidate';f.write_text('#!'+__import__('sys').executable+'\nraise SystemExit(7)\n');f.chmod(0o500)
 child=subprocess.run([__import__('sys').executable,'-B',str(H/'core-case.py'),str(dummy),'3'],capture_output=True,timeout=15)
 assert child.returncode==7 and load(dummy/'3-baseline-warmup-exit.json')['model_exit_code']==7
out=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,explicitly_synthetic_records_and_traces=True,plan_sha256=m.sha(H/'method-draft.json'),negative_controls=negative,staged_files=14,complete_archive_roundtrip=True,masked_executable_preflights=preflights,unchanged_owned_helpers=sorted(owned),owned_helpers_and_main_flow_preserved=True,actual_nonzero_child_exit_preserved=True,unchanged_walk_and_complete_output_helpers=True,all_planned_frontiers_and_complete_output_arrays_exercised=True,three_state_pack_consumer_image_memory_oracles_exercised=True,source_sha256={f.name:m.sha(f)for f in H.glob('*.py')if f.name not in ['freeze-plan.py','test-freeze.py']})
with(H/'method-checks.json').open('x')as f:f.write(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,synthetic=True,refusals=len(negative),unchanged_owner_helpers=23,full24case_oracle_checked=True)))
