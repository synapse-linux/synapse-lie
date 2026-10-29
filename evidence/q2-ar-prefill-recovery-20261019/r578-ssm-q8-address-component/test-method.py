# SPDX-License-Identifier: MIT
"""Exercise the actual three-client scope/stage/failure boundary without a GPU."""
import ast,copy,hashlib,importlib.util,io,json,os,subprocess,sys,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];OLD=H.parent/'r573-q2-tile32-component'
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def functions(p):return {n.name:ast.dump(n) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
spec=importlib.util.spec_from_file_location('ssm_owner',H/'window-runner.py');keeper=importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
plan=json.loads((H/'method-draft.json').read_bytes())
old,new=functions(OLD/'window-runner.py'),functions(H/'window-runner.py')
changed={n for n in old if old[n]!=new[n]}
assert old.keys()==new.keys() and changed=={'stage_bundle','validate_scope','validate_preflight','main'}
text=(H/'window-runner.py').read_text()
text=text.replace("for name in p['fixture_names']:","for name in ('fixture',):")
text=text.replace('            validate_preflight(json.loads(check.stdout),name)',
    "        info = json.loads((root/'fixture-preflight.log').read_text())\n        validate_preflight(info)")
f=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='main')
assert ast.dump(f)==old['main'],'Owned main lifecycle differs beyond masked preflight selection'
assert (H/'launch-window.py').read_bytes()==(OLD/'launch-window.py').read_bytes()
assert (H/'drive-window.py').read_bytes()==(OLD/'drive-window.py').read_bytes()
rejected=[]
def reject(label,call):
    try:call()
    except (AssertionError,RuntimeError,ValueError,KeyError,TypeError):rejected.append(label)
    else:raise AssertionError('Accepted '+label)
with tempfile.TemporaryDirectory(prefix='CPU-method-',dir=H) as directory:
    root=Path(directory);absent=root/'absent'
    keeper.validate_scope(plan,absent,method_only=True)
    reject('draft',lambda:keeper.validate_scope(plan,absent))
    reject('existing-root',lambda:keeper.validate_scope(plan,root,method_only=True))
    tree=ast.parse((H/'window-runner.py').read_text())
    scope=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_scope')
    expected=ast.literal_eval(next(n.value for n in scope.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expected' for t in n.targets)))
    for key,value in expected.items():
        wrong=copy.deepcopy(plan)
        if type(value) is bool:wrong[key]=not value
        elif type(value) is int:wrong[key]=value+1
        elif type(value) is str:wrong[key]=value+'-wrong'
        elif type(value) is dict:wrong[key]['unexpected']=True
        elif type(value) is list:wrong[key].append('unexpected')
        else:raise AssertionError(key)
        reject('scope-'+key,lambda p=wrong:keeper.validate_scope(p,absent,method_only=True))
    raw=(H/'method-draft.json').read_bytes();want=hashlib.sha256(raw).hexdigest()
    def receive(frame,digest=want):
        keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=io.BytesIO(frame)),argv=['runner',digest])
        return keeper.receive_plan()
    frame=len(raw).to_bytes(8,'big')+raw;assert receive(frame)==(raw,plan)
    for name,data in [('zero',bytes(8)),('large',(1048577).to_bytes(8,'big')),('short',frame[:-1])]:
        reject('frame-'+name,lambda data=data:receive(data))
    reject('frame-hash',lambda:receive(frame,'0'*64))
    files={n:R/f for n,f in plan['local_inputs'].items()}
    data=io.BytesIO()
    with tarfile.open(fileobj=data,mode='w') as t:
        for n,p in files.items():t.add(p,arcname=n,recursive=False)
    data.seek(0);stage=root/'stage';stage.mkdir()
    keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=data));keeper.stage_bundle(stage,plan)
    for n in files:
        assert sha(stage/n)==plan['staged_sha256'][n]
        assert os.access(stage/n,os.X_OK)==(n.endswith('.py') or n.startswith('fixture-'))
    for name in plan['fixture_names']:
        child=subprocess.run([str(stage/name),'--build-info'],capture_output=True,timeout=20);assert child.returncode==0
        info=json.loads(child.stdout);keeper.validate_preflight(info,name)
        for k,v in [('operator','wrong'),('target','gfx1201'),('model_inference',True),('performance_assessed',True),('extra',0)]:
            reject('preflight-'+name+'-'+k,lambda k=k,v=v,n=name:keeper.validate_preflight(dict(info,**{k:v}),n))
    for kind in ('unknown','traversal','missing','duplicate','symlink','hardlink','zero','size','hash'):
        payload=io.BytesIO();target='review.py'
        with tarfile.open(fileobj=payload,mode='w') as t:
            if kind=='duplicate':
                for _ in range(2):t.add(files[target],arcname=target,recursive=False)
            elif kind!='missing':
                name='../escape' if kind=='traversal' else 'unknown' if kind=='unknown' else target
                e=tarfile.TarInfo(name);b=files[target].read_bytes();e.size=len(b)
                if kind in ('symlink','hardlink'):
                    e.type=tarfile.SYMTYPE if kind=='symlink' else tarfile.LNKTYPE;e.linkname='/etc/passwd';e.size=0
                if kind=='zero':e.size=0
                if kind=='size':b=b'x';e.size=1
                if kind=='hash':b=bytes([b[0]^1])+b[1:]
                t.addfile(e,io.BytesIO(b) if e.isfile() else None)
        payload.seek(0);dest=root/kind;dest.mkdir();keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=payload))
        reject('archive-'+kind,lambda:keeper.stage_bundle(dest,plan))
    failed=root/'failed-child';failed.mkdir();(failed/'plan.json').write_text(json.dumps(plan))
    for n in set(plan['case_image_files'].values()):(failed/n).write_bytes(b'CPU-only-no-GPU-image')
    dummy=failed/'fixture-raw';dummy.write_text('#!'+sys.executable+'\nraise SystemExit(7)\n');dummy.chmod(0o500)
    child=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(failed),'0'],capture_output=True,timeout=20)
    assert child.returncode==7
    assert json.loads((failed/'raw/fixture-exit.json').read_bytes())['actual_exit_code']==7
result=dict(passed=True,CPU_only=True,GPU_used=False,admission=False,plan_sha256=sha(H/'method-draft.json'),
    negative_controls=rejected,staged_files=len(files),owned_helpers_and_main_flow_preserved=True,
    actual_nonzero_child_exit_preserved=True,unchanged_owned_helpers=sorted(set(old)-changed),
    source_sha256={n:sha(H/n) for n in ('prepare-method.py','window-runner.py','core-case.py','test-method.py','replay.py','review.py')})
(H/'method-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,negative_controls=len(rejected),staged_files=len(files))),flush=True)
