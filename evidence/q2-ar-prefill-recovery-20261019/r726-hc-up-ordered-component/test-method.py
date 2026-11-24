# SPDX-License-Identifier: MIT
"""CPU-only executable checks for HC-up staging, failure propagation and full reviewer CLI."""
import ast,copy,hashlib,importlib.util,io,json,os,shutil,subprocess,sys,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];O=H.parent/'r707-hc-down-rowpair-component'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def functions(path):return {n.name:n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
spec=importlib.util.spec_from_file_location('hcu_owned_keeper',H/'window-runner.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);p=read(H/'method-draft.json')
a,b=functions(O/'window-runner.py'),functions(H/'window-runner.py');changed={n for n in a if ast.dump(a[n])!=ast.dump(b[n])}
assert set(a)==set(b)and changed=={'stage_bundle','validate_scope','validate_preflight','main'}
oldmain=ast.get_source_segment((O/'window-runner.py').read_text(),a['main']);newmain=ast.get_source_segment((H/'window-runner.py').read_text(),b['main'])
addition='    for item in p["installed_files"]:\n        if sha_file(item["path"]) != item["sha256"]:raise RuntimeError("installed oracle/runtime code changed")\n'
assert newmain.replace(addition,'')==oldmain
oldstage=copy.deepcopy(a['stage_bundle']);newstage=copy.deepcopy(b['stage_bundle']);next(n for n in oldstage.body if isinstance(n,ast.If)).test.comparators[0]=next(n for n in newstage.body if isinstance(n,ast.If)).test.comparators[0]
assert ast.dump(oldstage)==ast.dump(newstage)
for name in ['launch-window.py','drive-window.py']:
 assert (H/name).read_bytes()==(H.parent/'r720-attention-tagged-normal-model256k'/name).read_bytes()
controls=[]
def reject(label,call):
 try:call()
 except (AssertionError,RuntimeError,ValueError,KeyError,TypeError,FileNotFoundError):controls.append(label)
 else:raise AssertionError('Invalid input accepted: '+label)
with tempfile.TemporaryDirectory(prefix='lie-hcu-method-')as temporary:
 root=Path(temporary);absent=root/'absent';m.validate_scope(p,absent,method_only=True)
 reject('draft-cannot-admit',lambda:m.validate_scope(p,absent));reject('existing-root',lambda:m.validate_scope(p,root,method_only=True))
 expected=ast.literal_eval(next(n.value for n in b['validate_scope'].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets)))
 for key,value in expected.items():
  wrong=copy.deepcopy(p)
  wrong[key]=not value if type(value)is bool else value+1 if type(value)is int else value+'wrong'if type(value)is str else dict(value,unexpected=True)if isinstance(value,dict)else[*value,'wrong']if isinstance(value,list)else'wrong'
  reject('scope-'+key,lambda:m.validate_scope(wrong,absent,method_only=True))
 # The real added installed-code guard refuses changed or absent code before stage.
 node=next(n for n in b['main'].body if isinstance(n,ast.For)and isinstance(n.target,ast.Name)and n.target.id=='item')
 guard=compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'actual-installed-code-guard','exec')
 SDK=root/'installed-code';SDK.write_bytes(b'CPU code fixture');entry=dict(path=str(SDK),sha256=sha(SDK));namespace=dict(m.__dict__,p=dict(installed_files=[entry]));exec(guard,namespace)
 SDK.write_bytes(b'changed code');reject('changed-installed-code',lambda:exec(guard,namespace));SDK.unlink();reject('missing-installed-code',lambda:exec(guard,namespace))
 # Preflight identity logic uses a retained literal; no local HIP loader is available.
 identity=p['preflight_identities']['fixture-numerical'];m.validate_preflight(identity,'fixture-numerical')
 for key,value in [('operator','other'),('target','gfx1201'),('model_inference',True),('model_inference',0),('rows',1.0),('synthetic',1),('extra',0)]:
  reject('preflight-'+key+'-'+repr(value),lambda:m.validate_preflight(dict(identity,**{key:value}),'fixture-numerical'))
 reject('preflight-name',lambda:m.validate_preflight(identity,'other'))
 original_sys=m.sys
 try:
  raw=(H/'method-draft.json').read_bytes();digest=hashlib.sha256(raw).hexdigest()
  def receive(frame,want=digest):
   m.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=io.BytesIO(frame)),argv=['keeper',want]);return m.receive_plan()
  frame=len(raw).to_bytes(8,'big')+raw;assert receive(frame)==(raw,p)
  for name,data in [('zero',bytes(8)),('large',(1048577).to_bytes(8,'big')),('short',frame[:-1])]:reject('frame-'+name,lambda:receive(data))
  reject('frame-hash',lambda:receive(frame,'0'*64))
  files={n:R/f for n,f in p['local_inputs'].items()};data=io.BytesIO()
  with tarfile.open(fileobj=data,mode='w')as ar:
   for name,file in files.items():ar.add(file,arcname=name,recursive=False)
  data.seek(0);stage=root/'stage';stage.mkdir();m.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=data));m.stage_bundle(stage,p)
  assert all(sha(stage/name)==p['staged_sha256'][name]for name in files)
  assert all(os.access(stage/name,os.X_OK)==(name.endswith('.py')or name.startswith('fixture-'))for name in files)
  for kind in ['unknown','traversal','missing','duplicate','symlink','hardlink','zero','size','hash']:
   stream=io.BytesIO();file=files['review.py'];payload=file.read_bytes()
   with tarfile.open(fileobj=stream,mode='w')as ar:
    if kind!='missing':
     name='../escape'if kind=='traversal'else'unknown'if kind=='unknown'else'review.py';info=tarfile.TarInfo(name);info.size=len(payload)
     if kind in ['symlink','hardlink']:info.type=tarfile.SYMTYPE if kind=='symlink'else tarfile.LNKTYPE;info.linkname='/etc/passwd';info.size=0
     elif kind=='zero':info.size=0
     elif kind=='size':payload=b'x';info.size=1
     elif kind=='hash':payload=bytes([payload[0]^1])+payload[1:]
     ar.addfile(info,io.BytesIO(payload)if info.isfile()else None)
     if kind=='duplicate':ar.addfile(info,io.BytesIO(payload))
   destination=root/kind;destination.mkdir();stream.seek(0);m.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=stream));reject('stage-'+kind,lambda:m.stage_bundle(destination,p))
 finally:m.sys=original_sys
 # Execute the actual case wrapper against owned CPU-only child programs.
 def dummy_case(label,body,seconds=900):
  case=root/label;case.mkdir();plan=copy.deepcopy(p);plan['case_seconds']['numerical']=seconds;(case/'plan.json').write_text(json.dumps(plan))
  for name in plan['case_image_files']['numerical'].values():shutil.copyfile(files[name],case/name)
  program=case/'fixture-numerical';program.write_text('#!'+sys.executable+'\n'+body+'\n');program.chmod(0o500)
  return case,subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(case),'0'],capture_output=True,timeout=20)
 body='import hashlib,json,pathlib\np=json.loads(pathlib.Path("plan.json").read_text())\nfor role in ["parent","candidate"]:\n q=pathlib.Path("expected-"+role+".hsaco");assert hashlib.sha256(q.read_bytes()).hexdigest()==p["loaded_images"][role]["sha256"]\nraise SystemExit(7)'
 failed,child=dummy_case('failed-child',body);assert child.returncode==7
 assert read(failed/'numerical/fixture-exit.json')['actual_exit_code']==7
 timed,child=dummy_case('timed-child','import time\ntime.sleep(30)',10.05);status=read(timed/'numerical/fixture-exit.json')
 assert child.returncode==124 and status['timed_out']and status['actual_exit_code']<0
 # Full staged reviewer CLI over clearly CPU-generated data; no fixture executable
 # is invoked, and none of these data are admitted as GPU numerical evidence.
 sys.path.insert(0,str(R/'tools/qualification'));from test_hc_up_subwave_review import CompleteReviewControls
 CompleteReviewControls.setUpClass()
 # CPU-generated records use this plan's actual compiled image identities.
 # Rebind only the dummy capture files, never the numerical oracle or GPU data.
 report=read(CompleteReviewControls.root/'loaded-codeobjects.json')
 for role in ['parent','candidate']:
  image=files['expected-'+role+'.hsaco'];payload=image.read_bytes()
  for prefix in ['expected-','loaded-']:
   (CompleteReviewControls.root/(prefix+role+('.hsaco'if prefix=='expected-'else'-storage.hsaco'))).write_bytes(payload)
  target=next(row for row in report['targets']if row['name']==role)
  target.update(expected_prefix_bytes=len(payload),loaded_storage_bytes=len(payload))
 (CompleteReviewControls.root/'loaded-codeobjects.json').write_text(json.dumps(report))
 try:
  fixture=CompleteReviewControls('test_complete_entrypoint_with_CPU_records');fixture.setUp();shutil.copytree(fixture.root,stage/'numerical')
  child_raw=(json.dumps(p['child_plans']['numerical'],sort_keys=True,indent=2)+'\n').encode();(stage/'numerical/plan.json').write_bytes(child_raw)
  raw=(json.dumps(p,sort_keys=True,indent=2)+'\n').encode();(stage/'plan.json').write_bytes(raw);want=hashlib.sha256(raw).hexdigest()
  def review(digest=want):return subprocess.run([sys.executable,'-B',str(stage/'review.py'),str(stage),digest],capture_output=True,timeout=60)
  result=review();assert result.returncode==0,result.stderr.decode()+result.stdout.decode()
  saved=read(stage/'independent-review.json');assert saved['passed']and saved['full_output_pairs']==263
  assert review('0'*64).returncode==1;controls.append('reviewer-CLI-plan-hash')
  status=stage/'numerical/fixture-exit.json';before=status.read_bytes();status.write_text(json.dumps(dict(actual_exit_code=7,timed_out=False)));assert review().returncode==1;controls.append('reviewer-CLI-actual-exit');status.write_bytes(before)
  expected=stage/'numerical/expected-candidate.hsaco';before=expected.read_bytes();expected.unlink();assert review().returncode==1;controls.append('reviewer-CLI-missing-exact-image');expected.write_bytes(before)
 finally:CompleteReviewControls.tearDownClass()
result=dict(passed=True,CPU_only=True,GPU_used=False,admission=False,plan_sha256=sha(H/'method-draft.json'),negative_controls=controls,staged_files=len(files),
 unchanged_owned_helpers=sorted(set(a)-changed),main_flow_preserved_except_early_installed_code_guard=True,
 actual_nonzero_child_exit7_preserved=True,actual_owned_child_timeout124_preserved=True,complete_staged_reviewer_CLI_checked=True,
 reviewer_positive_used_CPU_generated_arrays=True,actual_GPU_numerics=False,actual_operator_performance=False,
 new_local_HIP_fixture_preflight_executed=False,masked_fixture_preflight_required_in_future_window=True,
 source_sha256={n:sha(H/n)for n in ['method-draft.json','test-method.py','window-runner.py','core-case.py','review.py','launch-window.py','drive-window.py','external-check.py']})
(H/'method-checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,CPU_only=True,negative_controls=len(controls),unchanged_owned_helpers=len(result['unchanged_owned_helpers']),GPU_used=False)))
