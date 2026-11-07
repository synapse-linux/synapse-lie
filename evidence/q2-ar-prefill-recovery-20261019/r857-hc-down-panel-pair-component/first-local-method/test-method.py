# SPDX-License-Identifier: MIT
"""CPU-only sealed-stage/failure/live-shape checks; never run a GPU command."""
import ast,copy,hashlib,importlib.util,io,json,os,subprocess,sys,tarfile,tempfile,types,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];OLD=H.parent/'r764-hc-down-unroll4-component'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def functions(p):return {n.name:ast.dump(n)for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
def source_function(text,name):
 n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name);return ''.join(text.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
spec=importlib.util.spec_from_file_location('ssm_keeper',H/'window-runner.py');keeper=importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
p=json.loads((H/'method-draft.json').read_text());old,new=functions(OLD/'window-runner.py'),functions(H/'window-runner.py');assert old.keys()==new.keys()
changed={n for n in old if old[n]!=new[n]};assert changed=={'stage_bundle','validate_preflight','validate_scope','main'},changed
main=source_function((OLD/'window-runner.py').read_text(),'main').replace('review-hc-down-unroll4-window.py','review-hc-down-panel-pair-window.py')
assert ast.dump(ast.parse(main).body[0])==new['main']
for n in ['launch-window.py','drive-window.py']:assert(H/n).read_bytes()==(OLD/n).read_bytes()
rejected=[]
def reject(label,call):
 try:call()
 except(AssertionError,RuntimeError,ValueError,KeyError,TypeError):rejected.append(label)
 else:raise AssertionError('Accepted '+label)
with tempfile.TemporaryDirectory(dir=H,prefix='CPU-method-')as tmp:
 root=Path(tmp);keeper.validate_scope(p,root/'absent',method_only=True)
 reject('draft-cannot-admit',lambda:keeper.validate_scope(p,root/'absent'))
 reject('existing-scope',lambda:keeper.validate_scope(p,root,method_only=True))
 for key in ['schema','label','whole_seconds','per_command_seconds','cpu_limit_mc','future_grant','leases','lease_policy','cases','case_seconds','fixture_argv','component_specs','operation_contract','loaded_images','local_inputs','staged_sha256','staged_sizes','installed_files','fixed_environment','ports','model_inference','performance_assessed','quality_assessed','production_default_changed','min_disk_free_bytes','min_memory_available_kib','runtime_min_memory_available_kib']:
  bad=copy.deepcopy(p);bad[key]=None;reject('scope-'+key,lambda bad=bad:keeper.validate_scope(bad,root/'absent',method_only=True))
 for mode in [True,1.0,4]:
  bad=copy.deepcopy(p);bad['component_specs'][0]['comparison_id']=mode
  reject('component-mode-'+str(mode),lambda bad=bad:keeper.validate_scope(bad,root/'absent',method_only=True))
 raw=(H/'method-draft.json').read_bytes();frame=len(raw).to_bytes(8,'big')+raw
 def receive(data,want=None):
  keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=io.BytesIO(data)),argv=['runner',want or hashlib.sha256(raw).hexdigest()]);return keeper.receive_plan()
 assert receive(frame)==(raw,p)
 for label,data in [('zero',bytes(8)),('large',(1048577).to_bytes(8,'big')),('short',frame[:-1])]:reject('frame-'+label,lambda data=data:receive(data))
 reject('frame-sha',lambda:receive(frame,'0'*64))
 files={n:R/path for n,path in p['local_inputs'].items()};payload=io.BytesIO()
 with tarfile.open(fileobj=payload,mode='w')as archive:
  for name,path in files.items():archive.add(path,arcname=name,recursive=False)
 payload.seek(0);stage=root/'stage';stage.mkdir();keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=payload));keeper.stage_bundle(stage,p)
 for name in files:
  assert sha(stage/name)==p['staged_sha256'][name]
  assert os.access(stage/name,os.X_OK)==(name.endswith('.py')or name in ['fixture'])
 identities={}
 for name in ['fixture']:
  # Local .155 lacks the HSA runtime SONAME. Validate against the actual
  # hash-bound masked preflight already executed in the R763 build. The new
  # remote keeper still executes its own masked preflight before GPU work.
  build=H.parent/'r763-hc-down-panel-pair-build-r2'
  recovered=json.loads((build/'corrected-saved-CPU-artifact-review.json').read_bytes())
  assert recovered['passed'] and recovered['failure_preserved']
  bp=json.loads((build/'masked-build-plan.json').read_bytes())
  w=build/bp['label']/'workspace'
  receipt=json.loads((w/'build-receipt.json').read_bytes())
  identity=json.loads((w/'masked-build-info.stdout').read_bytes())
  assert identity==receipt['binary']['build_info'] and sha(stage/name)==receipt['binary']['sha256']
  keeper.validate_preflight(identity,name);identities[name]=identity
  reject('preflight-mode-'+name,lambda identity=identity,name=name:keeper.validate_preflight(dict(identity,comparison=0),name))
  reject('preflight-name-'+name,lambda identity=identity:keeper.validate_preflight(identity,'unknown'))
 target='review-hc-down-panel-pair-window.py'
 for kind in ['unknown','traversal','missing','duplicate','symlink','hardlink','zero','size','hash']:
  payload=io.BytesIO()
  with tarfile.open(fileobj=payload,mode='w')as archive:
   if kind=='duplicate':
    for _ in range(2):archive.add(files[target],arcname=target,recursive=False)
   elif kind!='missing':
    name='../escape'if kind=='traversal'else'unknown'if kind=='unknown'else target
    entry=tarfile.TarInfo(name);data=files[target].read_bytes();entry.size=len(data)
    if kind in ['symlink','hardlink']:entry.type=tarfile.SYMTYPE if kind=='symlink'else tarfile.LNKTYPE;entry.linkname='/etc/passwd';entry.size=0
    if kind=='zero':entry.size=0
    if kind=='size':data=b'x';entry.size=1
    if kind=='hash':data=bytes([data[0]^1])+data[1:]
    archive.addfile(entry,io.BytesIO(data)if entry.isfile()else None)
  payload.seek(0);dest=root/kind;dest.mkdir();keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=payload));reject('archive-'+kind,lambda:keeper.stage_bundle(dest,p))
 for index in [0]:
  failed=root/('failed-'+str(index));failed.mkdir();q=copy.deepcopy(p)
  for name,path in files.items():shutil.copyfile(path,failed/name)
  part=q['component_specs'][index];dummy=failed/part['binary'];dummy.write_text('#!'+sys.executable+'\nraise SystemExit(7)\n');dummy.chmod(0o500)
  child=json.loads((failed/part['plan_file']).read_text());child['staged_sha256']['fixture']=sha(dummy)
  (failed/part['plan_file']).write_text(json.dumps(child));part['plan_sha256']=sha(failed/part['plan_file']);(failed/'plan.json').write_text(json.dumps(q))
  actual=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(failed),str(index)],capture_output=True,timeout=10)
  assert actual.returncode==7,actual.stderr
  exit_record=json.loads((failed/part['directory']/'fixture-exit.json').read_text());assert exit_record==dict(actual_exit_code=7,timed_out=False,argv=q['fixture_argv'])
result=dict(passed=True,CPU_only=True,GPU_used=False,admission=False,plan_sha256=sha(H/'method-draft.json'),negative_controls=rejected,staged_files=len(files),masked_preflight_identities=identities,local_masked_executable_ran=False,actual_saved_remote_build_preflight_reused=True,remote_runtime_preflight_still_mandatory=True,owned_helpers_and_main_flow_preserved=True,actual_nonzero_child_exit_preserved=True,unchanged_owned_helpers=sorted(set(old)-changed),source_sha256={n:sha(H/n)for n in ['prepare-method.py','window-runner.py','core-case.py','test-method.py','freeze-plan.py']})
(H/'method-checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,negative_controls=len(rejected),staged_files=len(files))))
