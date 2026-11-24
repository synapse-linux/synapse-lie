# SPDX-License-Identifier: MIT
"""CPU-only framing,scope,archive,input,loaded-image and exit-code negatives."""
import ast,copy,hashlib,importlib.util,io,json,os,subprocess,sys,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];OLD=H.parent/'r838-indexer-word-operator'
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def functions(p):return {n.name:ast.dump(n)for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
p=json.loads((H/'method-draft.json').read_bytes());keeper=module('keeper',H/'window-runner.py')
old,new=functions(OLD/'window-runner.py'),functions(H/'window-runner.py')
changed={n for n in old if old[n]!=new[n]}
assert old.keys()==new.keys()and changed=={'stage_bundle','validate_scope','validate_preflight','precheck','main','run_command'}
# Invert every main-flow edit and the usage description. The proven ownership,
# timeout,process-group and retirement control flow must remain byte-identical.
source=(H/'window-runner.py').read_text();donor=(OLD/'window-runner.py').read_text()
f=lambda s,n:next(ast.get_source_segment(s,x)for x in ast.parse(s).body if isinstance(x,ast.FunctionDef)and x.name==n)
main=f(source,'main').replace("for preflight_index,name in enumerate(p['fixture_names']):","for name in p['fixture_names']:")
main=main.replace("[str(root / name), '--suite','core','--build-info'], env=dict(masked,LIE_DIAG_INDEXER_WORD_MARK=str(preflight_index)),","[str(root / name), '--build-info'], env=masked,")
main=main.replace("name + f'-{preflight_index}-preflight.log'","name + '-preflight.log'")
main=main.replace("preflights[str(preflight_index)+'-'+name] = check.returncode",'preflights[name] = check.returncode')
assert main==f(donor,'main')
run=f(source,'run_command').replace('Whole original-model diagnostic process including loading,profiling and checks;not unprofiled throughput','Whole synthetic fixture process including output checks; not model throughput')
assert run==f(donor,'run_command')
for n in ['launch-window.py','drive-window.py','safe-extraction.py','replay.py']:assert (H/n).read_bytes()==(OLD/n).read_bytes()
assert 'for row in p["installed_files"]'in f(source,'precheck')
rejected=[]
def reject(label,call):
    try:call()
    except (AssertionError,RuntimeError,ValueError,KeyError,TypeError):rejected.append(label)
    else:raise AssertionError('Accepted '+label)
with tempfile.TemporaryDirectory(prefix='CPU-method-',dir=H)as directory:
    root=Path(directory);absent=root/'absent'
    keeper.validate_scope(p,absent,method_only=True)
    reject('draft',lambda:keeper.validate_scope(p,absent))
    reject('existing-root',lambda:keeper.validate_scope(p,root,method_only=True))
    scope=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
    expected=ast.literal_eval(next(n.value for n in scope.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets)))
    for key,value in expected.items():
        wrong=copy.deepcopy(p)
        if type(value)is bool:wrong[key]=not value
        elif type(value)is int:wrong[key]=value+1
        elif type(value)is str:wrong[key]=value+'-wrong'
        elif type(value)is dict:wrong[key]['unexpected']=True
        elif type(value)is list:wrong[key].append('unexpected')
        else:raise AssertionError(key)
        reject('scope-'+key,lambda p=wrong:keeper.validate_scope(p,absent,method_only=True))
    raw=(H/'method-draft.json').read_bytes();want=hashlib.sha256(raw).hexdigest()
    def receive(frame,digest=want):
        keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=io.BytesIO(frame)),argv=['runner',digest])
        return keeper.receive_plan()
    frame=len(raw).to_bytes(8,'big')+raw;assert receive(frame)==(raw,p)
    for name,data in [('zero',bytes(8)),('large',(1048577).to_bytes(8,'big')),('short',frame[:-1])]:reject('frame-'+name,lambda d=data:receive(d))
    reject('frame-hash',lambda:receive(frame,'0'*64))
    files={n:R/f for n,f in p['local_inputs'].items()};data=io.BytesIO()
    with tarfile.open(fileobj=data,mode='w')as t:
        for n,path in files.items():t.add(path,arcname=n,recursive=False)
    data.seek(0);stage=root/'stage';stage.mkdir()
    keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=data));keeper.stage_bundle(stage,p)
    for n in files:assert sha(stage/n)==p['staged_sha256'][n]
    for kind in ['unknown','traversal','missing','duplicate','symlink','hardlink','zero','size','hash']:
        payload=io.BytesIO();target='review.py'
        with tarfile.open(fileobj=payload,mode='w')as t:
            if kind=='duplicate':
                for _ in range(2):t.add(files[target],arcname=target,recursive=False)
            elif kind!='missing':
                name='../escape'if kind=='traversal'else'unknown'if kind=='unknown'else target
                entry=tarfile.TarInfo(name);b=files[target].read_bytes();entry.size=len(b)
                if kind in ['symlink','hardlink']:
                    entry.type=tarfile.SYMTYPE if kind=='symlink'else tarfile.LNKTYPE;entry.linkname='/etc/passwd';entry.size=0
                if kind=='zero':entry.size=0
                if kind=='size':b=b'x';entry.size=1
                if kind=='hash':b=bytes([b[0]^1])+b[1:]
                t.addfile(entry,io.BytesIO(b)if entry.isfile()else None)
        payload.seek(0);dest=root/kind;dest.mkdir();keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=payload))
        reject('archive-'+kind,lambda:keeper.stage_bundle(dest,p))
    info=p['preflight_identities']['fixture-model'];keeper.validate_preflight(info,'fixture-model')
    for k,v in [('suite','lite'),('mode','mtp'),('execution','direct'),('synthetic',True),('extra',0)]:
        reject('preflight-'+k,lambda k=k,v=v:keeper.validate_preflight(dict(info,**{k:v}),'fixture-model'))
    case=module('case_worker',H/'core-case.py');review=module('case_review',H/'review.py')
    os.environ['LIE_DIAG_INDEXER_FLOAT_CARRY']='1';os.environ['LD_PRELOAD']='CPU-invalid-inheritance'
    for i,s in enumerate(p['case_specs']):
        argv,env=case.arguments(stage,i,p)
        assert 'LIE_DIAG_INDEXER_FLOAT_CARRY'not in env and 'LD_PRELOAD'not in env
        assert env['LIE_DIAG_INDEXER_WORD_MARK']==str(int(s['candidate']))
        assert argv[7]==str(stage/'fixture-model')and '--mtp'not in argv
    del os.environ['LIE_DIAG_INDEXER_FLOAT_CARRY'];del os.environ['LD_PRELOAD']
    # A deliberately failing CPU profiler proves original application status
    # survives the worker; it never loads a HIP binary or creates model output.
    failed=root/'failed-child';failed.mkdir();fake=failed/'CPU-profiler'
    fake.write_text('#!'+sys.executable+'\nraise SystemExit(7)\n');fake.chmod(0o500)
    q=copy.deepcopy(p);q['profiler_path']=str(fake)
    (failed/'plan.json').write_text(json.dumps(q))
    for role in p['case_specs'][0]['loaded_roles'].values():
        (failed/('expected-'+role+'.hsaco')).write_bytes(b'CPU-only-no-GPU-image')
    child=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(failed),'0'],capture_output=True,timeout=20)
    ex=json.loads((failed/'0-profile-control-8192-exit.json').read_text())
    assert child.returncode==ex['actual_exit_code']==ex['model_exit_code']==7 and ex['independent_case_review_exit']is None
    # Exercise the independent reviewer against a real retained8K trace and
    # original output. Loaded-image receipts here are CPU fixtures only.
    import shutil
    fixture=stage;stem='0-profile-control-8192'
    base=H.parent/'r822-q8-compatible-model256k/lie-q8-compatible-model256k-20261106-r822'
    shutil.copyfile(base/(stem+'.jsonl'),fixture/(stem+'.jsonl'))
    image=fixture/(stem+'-images');image.mkdir();targets=[]
    for role in ['parent','candidate']:
        kind=p['case_specs'][0]['loaded_roles'][role]
        raw=(fixture/('expected-'+kind+'.hsaco')).read_bytes()
        for name in ['expected-'+role+'.hsaco','loaded-'+role+'-storage.hsaco']:(image/name).write_bytes(raw)
        targets.append(dict(name=role,expected_prefix_bytes=len(raw),loaded_storage_bytes=len(raw)))
    (image/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=4,targets=targets)))
    for suffix in ['-storage.json','.log']:shutil.copyfile(base/(stem+suffix),fixture/(stem+suffix))
    (fixture/(stem+'-command.json')).write_text(json.dumps(case.record(fixture,0,p)))
    (fixture/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None)))
    trace=next((base/(stem+'-profile')).rglob('*_kernel_trace.csv'));dest=fixture/(stem+'-profile');dest.mkdir()
    shutil.copyfile(trace,dest/trace.name)
    assert review.case(fixture,0,p)['passed']
    loaded=image/'loaded-parent-storage.hsaco';raw=loaded.read_bytes();loaded.write_bytes(raw+b'x')
    reject('loaded-image-appended-byte',lambda:review.case(fixture,0,p));loaded.write_bytes(raw)
    command=fixture/(stem+'-command.json');raw=command.read_bytes();wrong=json.loads(raw)
    wrong['env_delta']['LIE_DIAG_INDEXER_WORD_MARK']='1';command.write_text(json.dumps(wrong))
    reject('wrong-actual-switch',lambda:review.case(fixture,0,p));command.write_bytes(raw)
    raw=(fixture/(stem+'.jsonl')).read_bytes();rows=[json.loads(l)for l in raw.splitlines()]
    next(x for x in rows if x['event']=='job')['mtp_accepted_tokens']=1
    (fixture/(stem+'.jsonl')).write_text('\n'.join(json.dumps(x)for x in rows)+'\n')
    reject('unexpected-MTP',lambda:review.case(fixture,0,p))
result=dict(passed=True,CPU_only=True,GPU_used=False,admission=False,plan_sha256=sha(H/'method-draft.json'),
    negative_controls=rejected,unchanged_owned_helpers=sorted(set(old)-changed),
    owned_main_control_flow_inverted_exactly=True,actual_nonzero_child_exit_preserved=True,
    remote_masked_preflight_required=True,local_HIP_preflight_executed=False,
    retained_real_trace_reviewer_exercised=True,CPU_fixture_loaded_receipts_are_not_GPU_evidence=True,
    source_sha256={f.name:sha(f)for f in H.glob('*.py')})
(H/'method-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,negative_controls=len(rejected),staged_files=len(files))))
