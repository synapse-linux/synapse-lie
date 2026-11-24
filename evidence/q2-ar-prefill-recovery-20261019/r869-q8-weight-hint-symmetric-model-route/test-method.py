# SPDX-License-Identifier: MIT
"""CPU-only scope/transport/trace and failure controls; never model inference."""
import ast,copy,csv,hashlib,importlib.util,io,json,os,shutil,subprocess,sys,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];O=H.parent/'r842-indexer-word-model-route';REF=H.parent/'r864-q8-weight-hint-model-route'
read=lambda p:json.loads(Path(p).read_bytes());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
p=read(H/'method-draft.json');keeper=load('q8_model_keeper',H/'window-runner.py');case=load('q8_model_case',H/'core-case.py');review=load('q8_model_review',H/'review.py')
def functions(path):return {x.name:ast.dump(x)for x in ast.parse(path.read_text()).body if isinstance(x,ast.FunctionDef)}
a,b=functions(REF/'window-runner.py'),functions(H/'window-runner.py');changed={n for n in a if a[n]!=b[n]}
assert a.keys()==b.keys()and changed<={'validate_scope','validate_preflight'}and 'validate_scope'in changed
def func(path,name):return next(ast.get_source_segment(path.read_text(),x)for x in ast.parse(path.read_text()).body if isinstance(x,ast.FunctionDef)and x.name==name)
assert func(H/'window-runner.py','main')==func(REF/'window-runner.py','main')
for name in ['launch-window.py','drive-window.py','safe-extraction.py','replay.py']:assert(H/name).read_bytes()==(O/name).read_bytes()
rejected=[]
def reject(label,call):
 try:call()
 except (ValueError,AssertionError,RuntimeError,TypeError,KeyError,IndexError):rejected.append(label)
 else:raise AssertionError('Invalid CPU fixture accepted:'+label)
with tempfile.TemporaryDirectory(prefix='CPU-method-',dir=H)as tmp:
 root=Path(tmp);absent=root/'absent';keeper.validate_scope(p,absent,method_only=True)
 reject('draft',lambda:keeper.validate_scope(p,absent));reject('existing',lambda:keeper.validate_scope(p,root,method_only=True))
 tree=ast.parse(func(H/'window-runner.py','validate_scope'))
 expected=ast.literal_eval(next(x.value for x in tree.body[0].body if isinstance(x,ast.Assign)and any(isinstance(y,ast.Name)and y.id=='expected'for y in x.targets)))
 for key,value in expected.items():
  bad=copy.deepcopy(p)
  if type(value)is bool:bad[key]=not value
  elif type(value)is int:bad[key]=value+1
  elif type(value)is str:bad[key]=value+'-wrong'
  elif type(value)is dict:bad[key]['unexpected']=True
  elif type(value)is list:bad[key].append('unexpected')
  else:raise AssertionError(key)
  reject('scope-'+key,lambda bad=bad:keeper.validate_scope(bad,absent,method_only=True))
 raw=(H/'method-draft.json').read_bytes();want=hashlib.sha256(raw).hexdigest()
 def receive(data,digest=want):
  keeper.sys=types.SimpleNamespace(argv=['runner',digest],stdin=types.SimpleNamespace(buffer=io.BytesIO(data)))
  return keeper.receive_plan()
 frame=len(raw).to_bytes(8,'big')+raw;assert receive(frame)==(raw,p)
 for name,data in [('zero',bytes(8)),('large',(1048577).to_bytes(8,'big')),('short',frame[:-1])]:reject('frame-'+name,lambda data=data:receive(data))
 reject('frame-hash',lambda:receive(frame,'0'*64))
 payload=io.BytesIO()
 with tarfile.open(fileobj=payload,mode='w')as t:
  for name,path in p['local_inputs'].items():t.add(R/path,arcname=name,recursive=False)
 stage=root/'stage';stage.mkdir();payload.seek(0);keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=payload));keeper.stage_bundle(stage,p)
 for name,digest in p['staged_sha256'].items():assert sha(stage/name)==digest
 for kind in ['unknown','traversal','missing','duplicate','symlink','hardlink','zero','size','hash']:
  data=io.BytesIO();source=stage/'review.py'
  with tarfile.open(fileobj=data,mode='w')as t:
   if kind=='duplicate':
    for _ in range(2):t.add(source,arcname='review.py',recursive=False)
   elif kind!='missing':
    name='../escape'if kind=='traversal'else'unknown'if kind=='unknown'else'review.py';row=tarfile.TarInfo(name);bits=source.read_bytes()
    if kind in ['symlink','hardlink']:row.type=tarfile.SYMTYPE if kind=='symlink'else tarfile.LNKTYPE;row.linkname='/etc/passwd';bits=b''
    if kind=='zero':bits=b''
    if kind=='size':bits=b'x'
    if kind=='hash':bits=bytes([bits[0]^1])+bits[1:]
    row.size=len(bits);t.addfile(row,io.BytesIO(bits)if row.isfile()else None)
  data.seek(0);dest=root/kind;dest.mkdir();keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=data));reject('archive-'+kind,lambda:keeper.stage_bundle(dest,p))
 info=p['preflight_identities']['fixture-model'];keeper.validate_preflight(info,'fixture-model')
 for k,v in [('suite','lite'),('mode','mtp'),('execution','direct'),('synthetic',True),('extra',0)]:reject('identity-'+k,lambda k=k,v=v:keeper.validate_preflight(dict(info,**{k:v}),'fixture-model'))
 os.environ['LIE_DIAG_INDEXER_WORD_MARK']='1';os.environ['LD_PRELOAD']='CPU-invalid'
 for i,s in enumerate(p['case_specs']):
  argv,env=case.arguments(stage,i,p)
  assert 'LD_PRELOAD'not in env and 'LIE_DIAG_INDEXER_WORD_MARK'not in env
  assert env['LIE_DIAG_Q8_WEIGHT_CACHE_HINT']==str(int(s['candidate']))and env['LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS']=='1'
  assert argv[8]==str(stage/'fixture-model')and '--hip-trace'in argv and '--mtp'not in argv
 del os.environ['LIE_DIAG_INDEXER_WORD_MARK'];del os.environ['LD_PRELOAD']
 failed=root/'failed-child';failed.mkdir();fake=failed/'CPU-profiler';fake.write_text('#!'+sys.executable+'\nraise SystemExit(7)\n');fake.chmod(0o500)
 bad=copy.deepcopy(p);bad['profiler_path']=str(fake);(failed/'plan.json').write_text(json.dumps(bad))
 for role in ['cu','hint']:(failed/('expected-'+role+'.hsaco')).write_bytes(b'CPU-only')
 child=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(failed),'0'],capture_output=True,timeout=20)
 ex=read(failed/'0-profile-control-8192-exit.json');assert child.returncode==ex['actual_exit_code']==ex['model_exit_code']==7
 oracle=load('q8_trace',R/'tools/qualification/q8-weight-hint-model-trace.py')
 base=O/read(O/'window-plan.json')['label'];trace=next((base/'0-profile-control-8192-profile').rglob('*_kernel_trace.csv'));rows=oracle.shared.load(trace)
 control=oracle.check(rows,False);renamed=copy.deepcopy(rows)
 for row in renamed:
  if row['Kernel_Name']==oracle.NATIVE:row['Kernel_Name']=oracle.HINT
 candidate=oracle.check(renamed,True);assert oracle.compare(control,candidate)['passed']
 for label,mutate in [('missing-target',lambda r:r.remove(next(x for x in r if x['Kernel_Name']==oracle.NATIVE))),('duplicate',lambda r:r.append(dict(r[0]))),('geometry',lambda r:next(x for x in r if x['Kernel_Name']==oracle.NATIVE).__setitem__('Workgroup_Size_X','32')),('LDS',lambda r:next(x for x in r if x['Kernel_Name']==oracle.NATIVE).__setitem__('LDS_Block_Size','0')),('scratch',lambda r:next(x for x in r if x['Kernel_Name']==oracle.NATIVE).__setitem__('Scratch_Size','4'))]:
  bad=copy.deepcopy(rows);mutate(bad);reject('trace-'+label,lambda:oracle.check(bad,False))
 reject('trace-wrong-arm',lambda:oracle.check(rows,True));reject('trace-empty',lambda:oracle.check([],False))
 # Explicit artificial API fixtures, not an executed HIP/API/graph witness.
 target=[x for x in rows if x['Kernel_Name']==oracle.NATIVE];at=int(target[48]['Start_Timestamp'])-1000
 api=stage/'artificial_hip_api_trace.csv'
 with api.open('w')as f:
  writer=csv.DictWriter(f,fieldnames=['Function','Start_Timestamp','End_Timestamp']);writer.writeheader()
  for i,n in enumerate(['hipStreamBeginCapture','hipStreamEndCapture','hipGraphInstantiateWithFlags','hipGraphLaunch']):writer.writerow(dict(Function=n,Start_Timestamp=at-100+i*10,End_Timestamp=at-95+i*10))
 assert oracle.graph_api(api,rows,False)['passed']
 bits=api.read_bytes();api.write_bytes(bits.replace(b'hipGraphLaunch',b'NoGraphLaunch'))
 reject('API-missing-replay',lambda:oracle.graph_api(api,rows,False));api.write_bytes(bits)
 # Whole case reader against actual old output/trace plus explicit artificial
 # loaded-image/API/counter records. This can qualify the reader only.
 stem='0-profile-control-8192';shutil.copyfile(base/(stem+'.jsonl'),stage/(stem+'.jsonl'))
 (stage/(stem+'.log')).write_bytes((base/(stem+'.log')).read_bytes()+b'\n{"event":"q8_weight_cache_hint_model","selected":false,"native_submissions":96,"hint_submissions":0,"failed_submissions":0}\n')
 shutil.copyfile(base/(stem+'-storage.json'),stage/(stem+'-storage.json'))
 (stage/(stem+'-command.json')).write_text(json.dumps(case.record(stage,0,p)));(stage/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None)))
 images=stage/(stem+'-images');images.mkdir();targets=[]
 for role in ['parent','candidate']:
  name=p['case_specs'][0]['loaded_roles'][role]
  data=(stage/('expected-'+name+'.hsaco')).read_bytes()
  for suffix in ['expected-'+role+'.hsaco','loaded-'+role+'-storage.hsaco']:(images/suffix).write_bytes(data)
  targets.append(dict(name=role,expected_prefix_bytes=len(data),loaded_storage_bytes=len(data)))
 (images/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=40,targets=targets)))
 folder=stage/(stem+'-profile');folder.mkdir();shutil.copyfile(trace,folder/trace.name);shutil.copyfile(api,folder/api.name)
 assert review.case(stage,0,p)['passed']
 image=images/'loaded-parent-storage.hsaco';bits=image.read_bytes();image.write_bytes(bits+b'x');reject('loaded-appended-byte',lambda:review.case(stage,0,p));image.write_bytes(bits)
r=dict(passed=True,CPU_only=True,GPU_used=False,plan_sha256=sha(H/'method-draft.json'),negative_controls=rejected,
 unchanged_owned_helpers=sorted(set(a)-changed),owned_main_control_flow_unchanged_exactly=True,actual_nonzero_child_exit_preserved=True,
 remote_masked_preflight_required=True,local_HIP_preflight_executed=False,artificial_API_and_images_and_rename_not_GPU_evidence=True,
 source_sha256={f.name:sha(f)for f in H.glob('*.py')})
(H/'method-checks.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,negative_controls=len(rejected),unchanged_owned_helpers=len(r['unchanged_owned_helpers']))))
