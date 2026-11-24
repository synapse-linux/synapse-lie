# SPDX-License-Identifier: MIT
"""CPU-only frozen inventory, refusals and owned-child status verification."""
import ast,copy,hashlib,importlib.util,io,json,os,shutil,subprocess,sys,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];OLD=H.parent/'r485-q8-local-owner-component'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def functions(p):return {n.name:ast.dump(n)for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
spec=importlib.util.spec_from_file_location('hc_keeper',H/'window-runner.py');keeper=importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
p=json.loads((H/'method-draft.json').read_text());old,new=functions(OLD/'window-runner.py'),functions(H/'window-runner.py');assert old.keys()==new.keys()
changed={n for n in old if old[n]!=new[n]};assert changed=={'stage_bundle','validate_preflight','validate_scope','main'},changed
expected_main=ast.parse((OLD/'window-runner.py').read_text().replace('review-q8-compact-scales.py','review.py'))
assert next(ast.dump(n)for n in expected_main.body if isinstance(n,ast.FunctionDef)and n.name=='main')==new['main']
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
 for key in ['schema','label','whole_seconds','per_command_seconds','cpu_limit_mc','future_grant','leases','lease_policy','cases','case_seconds','fixture_argv','operation_contract','function_symbols','expected_image_sha256','local_inputs','staged_sha256','staged_sizes','installed_files','fixed_environment','ports','model_inference','performance_assessed','quality_assessed','production_default_changed','min_disk_free_bytes','min_memory_available_kib','runtime_min_memory_available_kib']:
  bad=copy.deepcopy(p);bad[key]=None;reject('scope-'+key,lambda bad=bad:keeper.validate_scope(bad,root/'absent',method_only=True))
 for key in ['actual_block_threads','metadata_max_threads','gate_stride','graph_arguments']:
  bad=copy.deepcopy(p);bad['operation_contract'][key]+=1;reject('operation-'+key,lambda bad=bad:keeper.validate_scope(bad,root/'absent',method_only=True))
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
  assert os.access(stage/name,os.X_OK)==(name.endswith('.py')or name=='fixture')
 identity=json.loads((R/'evidence/q2-ar-prefill-recovery-20261019/r768-hc-next-weights-qualifier-build-r2/lie-hc-next-weights-qualifier-build-20261106-r768/workspace/build-info.stdout').read_text());keeper.validate_preflight(identity)
 reject('preflight-identity',lambda:keeper.validate_preflight(dict(identity,operator='wrong-operator')))
 target='review.py'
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
 failed=root/'failed';failed.mkdir()
 for name in ['expected-parent.hsaco','expected-candidate.hsaco']:shutil.copyfile(files[name],failed/name)
 dummy=failed/'fixture';dummy.write_text('#!'+sys.executable+'\nraise SystemExit(7)\n');dummy.chmod(0o500)
 actual=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(failed),'0'],capture_output=True,timeout=10)
 assert actual.returncode==7,actual.stderr
 assert json.loads((failed/'fixture-exit.json').read_text())==dict(actual_exit_code=7,timed_out=False)
result=dict(passed=True,CPU_only=True,GPU_used=False,admission=False,plan_sha256=sha(H/'method-draft.json'),negative_controls=rejected,staged_files=len(files),masked_preflight_identity=identity,owned_helpers_and_main_flow_preserved=True,actual_nonzero_child_exit_preserved=True,unchanged_owned_helpers=sorted(set(old)-changed),source_sha256={n:sha(H/n)for n in ['prepare-method.py','window-runner.py','core-case.py','review.py','test-method.py','freeze-plan.py']})
(H/'method-checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,negative_controls=len(rejected),staged_files=len(files))))
