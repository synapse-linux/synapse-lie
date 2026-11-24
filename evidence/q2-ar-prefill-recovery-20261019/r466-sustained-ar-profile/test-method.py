# SPDX-License-Identifier: MIT
"""CPU-only adversarial tests of sustained-AR records, traces and ownership reuse."""
import ast,copy,csv,hashlib,importlib.util,io,json,os,subprocess,sys,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];OLD=H.parent/'r463-hc-fixed-surface-model256k'
load=lambda p:json.loads(Path(p).read_text())
def module(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def functions(p):return {n.name:ast.dump(n)for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
m=module('sustained_review',H/'review.py');c=module('sustained_case',H/'core-case.py');w=module('sustained_owner',H/'window-runner.py')
p=load(H/'method-draft.json');negative=[]
def reject(name,call):
 try:call()
 except(AssertionError,RuntimeError,ValueError,KeyError,IndexError,TypeError):negative.append(name)
 else:raise AssertionError('accepted '+name)
before,after=functions(OLD/'window-runner.py'),functions(H/'window-runner.py')
unchanged=sorted(set(before)-{'expected_specs','validate_scope'})
assert len(unchanged)==24 and all(before[n]==after[n]for n in unchanged)
assert before['main']==after['main']and before['stage_bundle']==after['stage_bundle']
assert(H/'core-case.py').read_bytes()==(OLD/'core-case.py').read_bytes()
legacy=functions(OLD/'profile-review.py');current=functions(H/'profile-review.py')
for name in ['sha','totals','duration_map','geometry']:assert legacy[name]==current[name]
node=next(n for n in ast.parse((H/'profile-review.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='compare_prefill_profiles')
node.name='compare_profiles';assert ast.dump(node)==legacy['compare_profiles']
for n in ['environment','command','storage_images']:assert functions(H/'review.py')[n]==functions(OLD/'review.py')[n]
assert m.expected_specs()==w.expected_specs()==p['case_specs']
w.validate_scope(p,H/'not-created',method_only=True)
reject('draft cannot admit',lambda:w.validate_scope(p,H/'not-created'))
node=next(n for n in ast.parse((H/'window-runner.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
fixed=ast.literal_eval(next(n.value for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets)))
for key in fixed:
 q=copy.deepcopy(p);q[key]=None
 reject('scope '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))
for key in ['local_inputs','staged_sha256','staged_sizes']:
 q=copy.deepcopy(p);q[key]={};reject('inventory '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))
for label,edit in [('order',lambda q:q['case_specs'].reverse()),('TG1',lambda q:q['case_specs'][0].__setitem__('tg',1)),('TG129',lambda q:q['case_specs'][3].__setitem__('tg',129)),('wrong-depth',lambda q:q['case_specs'][2].__setitem__('start',262144))]:
 q=copy.deepcopy(p);edit(q);reject(label,lambda:w.validate_scope(q,H/'not-created',method_only=True))
prior=load(OLD/'window-plan.json');saved=OLD/prior['label'];strong=load(saved/'strong-closure.json')
f=saved/'0-profile-control-8192.jsonl';assert m.sha(f)==strong['artifact_hashes'][f.name]
template=[json.loads(x)for x in f.read_text().splitlines()]
tokens=load(R/p['local_inputs']['tokens.json']);reference=load(H/'reference-frontiers.json')
fields=['Agent_Id','Dispatch_Id','Kernel_Name','Start_Timestamp','End_Timestamp','Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z']
def trace_fixture(depth,on):
 rows=[]
 def add(name,shape):
  i=len(rows)+1;rows.append(dict(zip(fields,['1',str(i),name,str(i*10000),str(i*10000+1000),*[str(x)for x in shape]])))
 for _ in range(depth//2048):
  add('CPU::EmbedKernel(',[256,1,1,2048*256,1,1])
  for _ in range(96):add(p['candidate_hc_kernel']if on else p['native_hc_kernel'],[256,1,1,1280,64,1])
 for _ in range(128):
  add('CPU::EmbedKernel(',[256,1,1,256,1,1])
  for _ in range(48):add('CPU::RouterTopKKernel<512u>(fixture)',[256,1,1,256,1,1])
  for _ in range(48):add('CPU::MoeEpilogueKernel(fixture)',[256,1,1,256,1,1])
 return rows
def write_trace(f,rows):
 with f.open('w')as stream:
  wr=csv.DictWriter(stream,fieldnames=fields);wr.writeheader();wr.writerows(rows)
with tempfile.TemporaryDirectory(prefix='CPU-sustained-',dir=H)as temp:
 r=Path(temp)
 for n,path in p['local_inputs'].items():os.link(R/path,r/n)
 raw=(json.dumps(p,sort_keys=True,indent=2)+'\n').encode();(r/'plan.json').write_bytes(raw)
 for i,s in enumerate(m.expected_specs()):
  stem=str(i)+'-'+s['name'];depth=s['start'];rows=copy.deepcopy(template)
  rows[0]=dict(p['expected_identity'],ctx_start=depth,ctx_max=depth,frontier_count=1,output_limit=128)
  for x in rows:
   if x['event']=='input':x['physical_ids']=tokens[:depth]
   elif x['event']in ['job','walk_point']:
    x['prompt_tokens']=x['prefill_tokens']=depth;x['cached_tokens']=0;x['output_tokens']=128
    if x['event']=='job':x.update(prefill_calls=depth//2048,decode_calls=128,output_ids=reference['points'][depth//2048-1]['native_output_ids'])
  (r/(stem+'.jsonl')).write_text('\n'.join(json.dumps(x)for x in rows)+'\n')
  (r/(stem+'-command.json')).write_text(json.dumps(c.command_record(r,i,p)))
  (r/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None)))
  (r/(stem+'.log')).write_text('LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0\n')
  (r/(stem+'-storage.json')).write_bytes((r/'created-storage.json').read_bytes())
  image=c.prepare_images(r,i,p);targets=[]
  for role in ['parent','candidate']:
   raw=(image/('expected-'+role+'.hsaco')).read_bytes();(image/('loaded-'+role+'-storage.hsaco')).write_bytes(raw)
   targets.append(dict(name=role,expected_prefix_bytes=len(raw),loaded_storage_bytes=len(raw)))
  (image/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=36,targets=targets)))
  out=r/(stem+'-profile');out.mkdir();write_trace(out/'CPU_kernel_trace.csv',trace_fixture(depth,s['candidate']))
 result=m.check(r,m.sha(r/'plan.json'));assert result['passed']and result['actual_profiled_AR_steps']==512
 for i,s in enumerate(m.expected_specs()):
  stem=str(i)+'-'+s['name'];f=r/(stem+'-command.json');raw=f.read_bytes();v=json.loads(raw)
  for label,edit in [('selector',lambda q:q['env_delta'].__setitem__('LIE_DIAG_HC_DOWN_FIXED_SURFACE','0'if s['candidate']else'1')),('cache',lambda q:q['argv'].__setitem__(q['argv'].index('--kv-cache-ram-mb')+1,'4096')),('TG1',lambda q:q['argv'].__setitem__(q['argv'].index('--gen-tokens')+1,'1')),('MTP',lambda q:q['argv'].append('--mtp')),('chunk',lambda q:q['argv'].__setitem__(q['argv'].index('--prefill-chunk')+1,'1024')),('wrong-binary',lambda q:q['argv'].__setitem__(7,'wrong')),('perf-claim',lambda q:q.__setitem__('performance_assessed',True))]:
   q=copy.deepcopy(v);edit(q);f.write_text(json.dumps(q));reject(stem+' '+label,lambda:m.command(r,i,p))
  f.write_bytes(raw)
  f=r/(stem+'.jsonl');raw=f.read_bytes();v=[json.loads(x)for x in raw.splitlines()]
  for label,edit in [('last-output',lambda q:next(x for x in q if x['event']=='job')['output_ids'].__setitem__(-1,-1)),('input',lambda q:next(x for x in q if x['event']=='input')['physical_ids'].__setitem__(-1,-1)),('TG127',lambda q:next(x for x in q if x['event']=='job').__setitem__('decode_calls',127)),('snapshot',lambda q:next(x for x in q if x['event']=='job').__setitem__('checkpoint_restore_ns',1))]:
   q=copy.deepcopy(v);edit(q);f.write_text('\n'.join(json.dumps(x)for x in q)+'\n');reject(stem+' '+label,lambda:m.profile_check(r,i,p))
  f.write_bytes(raw)
 # Exercise final-step/count/geometry checks independently of command records.
 for i in [1,3]:
  s=m.expected_specs()[i];f=r/(str(i)+'-'+s['name']+'-profile/CPU_kernel_trace.csv');raw=f.read_bytes();v=trace_fixture(s['start'],True)
  for label,edit in [('one-step-only',lambda q:q.__delitem__(slice(-(127*97),None))),('missing-final-router',lambda q:q[-96].__setitem__('Kernel_Name','wrong')),('missing-final-epilogue',lambda q:q[-1].__setitem__('Kernel_Name','wrong')),('prefill-matrix-in-AR',lambda q:q[-1].__setitem__('Kernel_Name',p['candidate_hc_kernel'])),('last-native-fallback',lambda q:q[-128*97-1].__setitem__('Kernel_Name',p['native_hc_kernel'])),('duplicate-dispatch',lambda q:q[-1].__setitem__('Dispatch_Id',q[-2]['Dispatch_Id'])),('bad-span',lambda q:q[-1].__setitem__('End_Timestamp',q[-1]['Start_Timestamp'])),('bad-grid',lambda q:q[1].__setitem__('Grid_Size_X','2560'))]:
   q=copy.deepcopy(v);edit(q);write_trace(f,q);reject(s['name']+' '+label,lambda:m.P.trace_check(f,True,p,s['start']))
  f.write_bytes(raw)
 for label,edit in [('last-geometry',lambda q:q['steps'][-1]['geometry'][0].__setitem__(-1,999)),('kernel-sum',lambda q:q['decode_durations_ns'].__setitem__('wrong',1)),('span',lambda q:q['decode'].__setitem__('span_ns',q['decode']['span_ns']+1))]:
  q=copy.deepcopy(result['profiles'][1]);edit(q);reject(label,lambda:m.P.compare_profiles(result['profiles'][0],q))
 image=r/'1-profile-candidate-8192-images/loaded-candidate-storage.hsaco';raw=image.read_bytes();image.write_bytes((r/'expected-parent.hsaco').read_bytes());reject('wrong-module',lambda:m.storage_images(r,1,p));image.write_bytes(raw)
 # Preserve a real child status without starting rocprof or any model.
 dummy=r/'dummy';dummy.mkdir();dp=copy.deepcopy(p);dp['profiler_path']=str(dummy/'fake-profiler')
 (dummy/'plan.json').write_text(json.dumps(dp));fake=dummy/'fake-profiler';fake.write_text('#!'+sys.executable+'\nraise SystemExit(7)\n');fake.chmod(0o500)
 for role in ['parent','candidate']:os.link(r/('expected-'+role+'.hsaco'),dummy/('expected-'+role+'.hsaco'))
 child=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(dummy),'0'],capture_output=True,timeout=15)
 assert child.returncode==7 and load(dummy/'0-profile-control-8192-exit.json')['model_exit_code']==7
 preflights=[]
 for n in ['qwen-control','qwen-candidate']:
  child=subprocess.run([str(r/n),'--suite','core','--build-info'],capture_output=True,timeout=20)
  assert child.returncode==0;w.validate_preflight(json.loads(child.stdout),p,n)
  preflights.append(dict(binary=n,actual_exit_code=0))
 # A synthetic 200ms pause must remain in the complete interval ledger.
 control=trace_fixture(8192,False);candidate=trace_fixture(8192,True)
 boundary=(8192//2048)*97+64*97
 for row in candidate[boundary:]:
  for key in ['Start_Timestamp','End_Timestamp']:row[key]=str(int(row[key])+200000000)
 a,b=r/'gap-control.csv',r/'gap-candidate.csv';write_trace(a,control);write_trace(b,candidate)
 ledger=m.P.compare_profiles(m.P.trace_check(a,False,p,8192),m.P.trace_check(b,True,p,8192))['decode']
 assert ledger['interval_deltas_ns']['kernel_ns']==0
 assert ledger['interval_deltas_ns']['span_ns']==ledger['interval_deltas_ns']['gap_ns']==200000000
 assert ledger['closure_residual_ns']==0
 # Adapt the ACTUAL hash-bound cold trace into an explicitly synthetic128-step
 # parser fixture. This proves CSV compatibility, not a measured sustained run.
 oldproof=load(saved/'0-profile-control-8192-case-review.json');csvpath=saved/oldproof['path']
 assert m.sha(csvpath)==strong['artifact_hashes'][oldproof['path']]
 with csvpath.open()as stream:actual=list(csv.DictReader(stream))
 actual.sort(key=lambda row:(int(row['Start_Timestamp']),int(row['End_Timestamp'])))
 split=next(i for i,row in enumerate(actual)if '::EmbedKernel('in row['Kernel_Name']and int(row['Grid_Size_X'])==256)
 prefix,step=actual[:split],actual[split:];assert step
 start=min(int(x['Start_Timestamp'])for x in step);end=max(int(x['End_Timestamp'])for x in step)
 base=max(int(x['End_Timestamp'])for x in prefix)+1000;derived=list(prefix)
 for index in range(128):
  offset=base-start+index*(end-start+1000)
  for raw in step:
   row=dict(raw)
   for key in ['Start_Timestamp','End_Timestamp']:row[key]=str(int(row[key])+offset)
   derived.append(row)
 for index,row in enumerate(derived):row['Dispatch_Id']=str(index+1)
 # Preserve all real CSV fields in this compatibility fixture.
 f=r/'actual-cold-derived-synthetic128.csv'
 with f.open('w')as stream:
  wr=csv.DictWriter(stream,fieldnames=list(actual[0]));wr.writeheader();wr.writerows(derived)
 compatibility=m.P.trace_check(f,False,p,8192)
 assert compatibility['actual_decode_steps']==128 and compatibility['decode_counts']=={n:c*128 for n,c in oldproof['decode_counts'].items()}
 # Full real14-file archive roundtrip catches the R465 inventory mismatch.
 archive=r/'stage.tar'
 with tarfile.open(archive,'w',dereference=True)as tar:
  for n in p['local_inputs']:tar.add(r/n,arcname=n,recursive=False)
 destination=r/'roundtrip';destination.mkdir();stdin=w.sys.stdin
 with archive.open('rb')as stream:
  w.sys.stdin=types.SimpleNamespace(buffer=stream);w.stage_bundle(destination,p)
 w.sys.stdin=stdin
 assert all(m.sha(destination/n)==want for n,want in p['staged_sha256'].items())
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
  buf.seek(0);destination=r/defect;destination.mkdir();w.sys.stdin=types.SimpleNamespace(buffer=buf)
  reject('archive '+defect,lambda:w.stage_bundle(destination,p));w.sys.stdin=stdin
out=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,
 explicitly_synthetic_records_and_traces=True,complete_archive_roundtrip=True,plan_sha256=m.sha(H/'method-draft.json'),
 negative_controls=negative,staged_files=len(p['local_inputs']),
 masked_executable_preflights=preflights,unchanged_owned_helpers=unchanged,
 owned_helpers_and_main_flow_preserved=True,actual_nonzero_child_exit_preserved=True,
 all512_synthetic_steps_and_final_output_arrays_checked=True,
 synthetic_200ms_gap_complete_ledger_checked=True,
 actual_cold_CSV_compatibility_checked=True,actual_sustained_AR_measured=False,
 cold_trace_sha256=m.sha(csvpath),cold_trace_repetition_is_synthetic=True,
 source_sha256={f.name:m.sha(f)for f in H.glob('*.py')if f.name not in ['freeze-plan.py','test-freeze.py']})
(H/'method-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,synthetic=True,refusals=len(negative),unchanged_owner_functions=len(unchanged))))
