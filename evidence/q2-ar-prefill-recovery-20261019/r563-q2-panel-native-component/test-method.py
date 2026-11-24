# SPDX-License-Identifier: MIT
"""CPU-only checks of actual scope/stage/frame/failure paths; no inference."""
import ast
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import types

H = Path(__file__).resolve().parent
R = H.parents[2]
OLD = H.parent/'r551-q2-weight-panel-component'


def sha(path):
    with Path(path).open('rb')as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def functions(path):
    return {n.name:ast.dump(n)for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}


def main():
    assert all(os.environ.get(key)=='-1'for key in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
    spec = importlib.util.spec_from_file_location('mask_union_keeper',H/'window-runner.py')
    keeper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(keeper)
    plan = json.loads((H/'method-draft.json').read_text())
    old,new = functions(OLD/'window-runner.py'),functions(H/'window-runner.py')
    assert old.keys()==new.keys()
    changed = {name for name in old if old[name]!=new[name]}
    assert changed=={'stage_bundle','validate_preflight','validate_scope','main'},changed
    # The main flow changes three filenames only; all process/retirement logic remains exact.
    text = (H/'window-runner.py').read_text()
    normalized = next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name=='main')
    assert ast.dump(normalized).replace('review-q2-panel-native.py','review-q2-weight-panel.py')==old['main']
    assert (H/'launch-window.py').read_bytes()==(OLD/'launch-window.py').read_bytes()
    assert (H/'drive-window.py').read_bytes()==(OLD/'drive-window.py').read_bytes()
    assert 'StrictHostKeyChecking=yes' in (H/'collect.py').read_text()
    rejected = []

    def reject(label,call):
        try:
            call()
        except (AssertionError,RuntimeError,ValueError,KeyError,TypeError):
            rejected.append(label)
        else:
            raise AssertionError('Accepted '+label)

    with tempfile.TemporaryDirectory(prefix='CPU-method-',dir=H)as tmp:
        root=Path(tmp)
        keeper.validate_scope(plan,root/'absent',method_only=True)
        reject('draft-cannot-admit',lambda:keeper.validate_scope(plan,root/'absent'))
        reject('existing-scope',lambda:keeper.validate_scope(plan,root,method_only=True))
        changes=[('schema','old'),('label','old'),('whole_seconds',1201),('per_command_seconds',181),
            ('cpu_limit_mc',100001),('cpu_limit_mc',0),('future_grant',True),('leases',['unexpected']),
            ('lease_policy','other'),('cases',[]),('case_seconds',{'fixture':181}),('fixture_argv',['./wrong']),
            ('operation_contract',{}),('comparison_contract',{}),('numerical_contract',{}),('array_archive_uncompressed_bytes',0),('local_inputs',{}),('staged_sha256',{}),
            ('staged_sizes',{}),('loaded_images',{}),('installed_files',[{}]),('fixed_environment',{'extra':'1'}),
            ('ports',[8000]),('model_inference',True),('performance_assessed',True),('operator_performance_planned',False),('quality_assessed',True),
            ('production_default_changed',True),('image_role_purpose',{}),('CPU_review_requires',[]),('min_disk_free_bytes',0),('min_memory_available_kib',0),
            ('runtime_min_memory_available_kib',0),('graph_symbols',{}),('expected_image_sha256',{})]
        for key,value in changes:
            wrong=copy.deepcopy(plan);wrong[key]=value
            reject('scope-'+key,lambda wrong=wrong:keeper.validate_scope(wrong,root/'absent',method_only=True))
        for key,value in [('sha256','0'*64),('bytes',0)]:
            wrong=copy.deepcopy(plan);wrong['loaded_images']['parent'][key]=value
            reject('scope-image-'+key,lambda wrong=wrong:keeper.validate_scope(wrong,root/'absent',method_only=True))
        for label,key,value in [('candidate-missing-pack-ABI','actual_arguments',{'parent':14,'candidate':14,'pack':1}),
                ('candidate-old-grid','graph_grid',[640,1,3])]:
            wrong=copy.deepcopy(plan);wrong['numerical_contract'][key]=value
            reject(label,lambda wrong=wrong:keeper.validate_scope(wrong,root/'absent',method_only=True))
        raw_plan=(H/'method-draft.json').read_bytes()
        def receive(frame,want=None):
            keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=io.BytesIO(frame)),
                                            argv=['runner',want or hashlib.sha256(raw_plan).hexdigest()])
            return keeper.receive_plan()
        frame=len(raw_plan).to_bytes(8,'big')+raw_plan
        assert receive(frame)==(raw_plan,plan)
        for label,value in [('zero',(0).to_bytes(8,'big')),('large',(1048577).to_bytes(8,'big')),
                            ('short',frame[:-1])]:
            reject('frame-'+label,lambda value=value:receive(value))
        reject('frame-hash',lambda:receive(frame,'0'*64))
        files={name:R/path for name,path in plan['local_inputs'].items()}
        payload=io.BytesIO()
        with tarfile.open(fileobj=payload,mode='w')as tar:
            for name,path in files.items():tar.add(path,arcname=name,recursive=False)
        payload.seek(0);stage=root/'stage';stage.mkdir()
        keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=payload))
        keeper.stage_bundle(stage,plan)
        for name in files:
            assert sha(stage/name)==plan['staged_sha256'][name]
            assert os.access(stage/name,os.X_OK)==(name.endswith('.py')or name=='fixture')
        actual=subprocess.run([str(stage/'fixture'),'--build-info'],capture_output=True,timeout=20)
        assert actual.returncode==0
        identity=json.loads(actual.stdout);keeper.validate_preflight(identity)
        for key,value in [('operator','other'),('synthetic',False),('banks',24),('stored_k',640),('target','gfx1201'),('model_inference',True),('performance_assessed',True)]:
            reject('preflight-'+key,lambda key=key,value=value:keeper.validate_preflight(dict(identity,**{key:value})))
        target='review-q2-code-reuse.py'
        for omitted in ['review-q2-panel-native.py','expected-carry.hsaco','core-case.py']:
            payload=io.BytesIO()
            with tarfile.open(fileobj=payload,mode='w')as tar:
                for name,path in files.items():
                    if name!=omitted:tar.add(path,arcname=name,recursive=False)
            payload.seek(0);dest=root/('missing-'+omitted);dest.mkdir()
            keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=payload))
            reject('missing-'+omitted,lambda:keeper.stage_bundle(dest,plan))
        for kind in ['unknown','traversal','missing','duplicate','symlink','hardlink','zero','size','hash']:
            payload=io.BytesIO()
            with tarfile.open(fileobj=payload,mode='w')as tar:
                if kind=='duplicate':
                    for _ in range(2):tar.add(files[target],arcname=target,recursive=False)
                elif kind!='missing':
                    name='../escape'if kind=='traversal'else'unknown'if kind=='unknown'else target
                    entry=tarfile.TarInfo(name);data=files[target].read_bytes();entry.size=len(data)
                    if kind in ['symlink','hardlink']:
                        entry.type=tarfile.SYMTYPE if kind=='symlink'else tarfile.LNKTYPE
                        entry.linkname='/etc/passwd';entry.size=0
                    if kind=='zero':entry.size=0
                    if kind=='size':data=b'x';entry.size=1
                    if kind=='hash':data=bytes([data[0]^1])+data[1:]
                    tar.addfile(entry,io.BytesIO(data)if entry.isfile()else None)
            payload.seek(0);dest=root/kind;dest.mkdir()
            keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=payload))
            reject('archive-'+kind,lambda:keeper.stage_bundle(dest,plan))
        failed=root/'failed-child';failed.mkdir();(failed/'plan.json').write_text(json.dumps(plan))
        for role in ('parent','candidate'):(failed/('expected-'+role+'.hsaco')).write_bytes(b'CPU-only-non-GPU-image')
        dummy=failed/'fixture';dummy.write_text('#!'+sys.executable+'\nraise SystemExit(7)\n');dummy.chmod(0o500)
        child=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(failed),'0'],capture_output=True,timeout=10)
        assert child.returncode==7
        assert json.loads((failed/'fixture-exit.json').read_text())==dict(actual_exit_code=7,timed_out=False,argv=plan['fixture_argv'])
    result=dict(passed=True,CPU_only=True,GPU_used=False,admission=False,
        plan_sha256=sha(H/'method-draft.json'),negative_controls=rejected,staged_files=len(files),
        masked_preflight=dict(actual_exit_code=actual.returncode,identity=identity),
        owned_helpers_and_main_flow_preserved=True,actual_nonzero_child_exit_preserved=True,
        unchanged_owned_helpers=sorted(set(old)-changed),
        source_sha256={name:sha(H/name)for name in ['prepare-method.py','window-runner.py','core-case.py','test-method.py','replay.py']})
    with (H/'method-checks.json').open('x')as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,GPU_used=False,negative_controls=len(rejected),staged_files=len(files))),flush=True)


if __name__=='__main__':
    main()
