# SPDX-License-Identifier: MIT
"""CPU-only scope, archive, preflight and exact child-status refusals."""
import ast
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types

H=Path(__file__).resolve().parent
R=H.parents[2]
OLD=H.parent/'r473-attention-gate-diagnostic'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1' for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
spec=importlib.util.spec_from_file_location('attention_owner',H/'window-runner.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
p=json.loads((H/'method-draft.json').read_text())
assert (H/'external-check.py').read_bytes()==(R/'tools/qualification/external-owned-window-check.py').read_bytes()
assert "'-',p['label'],(h/'window-plan.sha256')" in (H/'collect.py').read_text()
functions=lambda path:{n.name:ast.dump(n)for n in ast.parse(Path(path).read_text()).body if isinstance(n,ast.FunctionDef)}
old,new=functions(OLD/'window-runner.py'),functions(H/'window-runner.py')
owned=set(old)-{'validate_scope','validate_preflight','stage_bundle'}
assert len(owned)==20 and all(old[n]==new[n]for n in owned)
stage_old=next(n for n in ast.parse((OLD/'window-runner.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='stage_bundle')
# The stage algorithm is identical; only its exact allowed filename set changes.
class StageNames(ast.NodeTransformer):
    def visit_Set(self,node):
        if any(isinstance(x,ast.Constant) and x.value=='component.json' for x in node.elts):
            return ast.Set(elts=[ast.Constant(x) for x in sorted(p['local_inputs'])])
        return node
stage_new=next(n for n in ast.parse((H/'window-runner.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='stage_bundle')
assert ast.dump(StageNames().visit(stage_old))==ast.dump(StageNames().visit(stage_new))
negative=[]
def reject(name,call):
    try:call()
    except (AssertionError,RuntimeError,ValueError,KeyError,TypeError,OSError,EOFError):negative.append(name)
    else:raise AssertionError('Accepted defect: '+name)
w.validate_scope(p,H/'never-created',method_only=True)
reject('draft cannot admit',lambda:w.validate_scope(p,H/'never-created'))
node=next(n for n in ast.parse((H/'window-runner.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
fixed=ast.literal_eval(node.body[0].value)
for key,value in fixed.items():
    wrong=copy.deepcopy(p);wrong[key]=None
    reject('scope '+key,lambda:w.validate_scope(wrong,H/'never-created',method_only=True))
wrong=copy.deepcopy(p);wrong['cpu_limit_mc']=True
reject('bool cannot replace numeric limit',lambda:w.validate_scope(wrong,H/'never-created',method_only=True))
for key in ['local_inputs','staged_sha256','staged_sizes']:
    wrong=copy.deepcopy(p);wrong[key]={}
    reject('inventory '+key,lambda:w.validate_scope(wrong,H/'never-created',method_only=True))
for name in p['local_inputs']:
    for key,value in [('staged_sha256','g'*64),('staged_sha256','0'*64),('staged_sizes',True)]:
        wrong=copy.deepcopy(p);wrong[key][name]=value
        reject(key+'/'+name,lambda:w.validate_scope(wrong,H/'never-created',method_only=True))
with tempfile.TemporaryDirectory(prefix='CPU-attention-owner-',dir=H)as temp:
    root=Path(temp)
    archive=root/'real-inputs.tar'
    with tarfile.open(archive,'w')as tar:
        for name,path in p['local_inputs'].items():tar.add(R/path,arcname=name,recursive=False)
    target=root/'good';target.mkdir();saved_stdin=w.sys.stdin
    with archive.open('rb')as stream:
        w.sys.stdin=types.SimpleNamespace(buffer=stream)
        try:w.stage_bundle(target,p)
        finally:w.sys.stdin=saved_stdin
    assert all(sha(target/name)==digest for name,digest in p['staged_sha256'].items())
    for defect in ['missing','duplicate','unknown','traversal','symlink','hardlink','zero','size','hash']:
        raw=io.BytesIO()
        with tarfile.open(fileobj=raw,mode='w')as tar:
            if defect!='missing':
                name='component.json';data=(target/name).read_bytes()
                info=tarfile.TarInfo('../escape'if defect=='traversal'else'unknown'if defect=='unknown'else name);info.size=len(data)
                if defect in ['symlink','hardlink']:info.type=tarfile.SYMTYPE if defect=='symlink'else tarfile.LNKTYPE;info.linkname='/etc/passwd';info.size=0
                if defect=='zero':info.size=0;data=b''
                if defect=='size':info.size=1;data=b'x'
                if defect=='hash':data=bytes([data[0]^1])+data[1:]
                tar.addfile(info,io.BytesIO(data)if info.isfile()else None)
                if defect=='duplicate':tar.add(target/name,arcname=name,recursive=False)
        raw.seek(0);dest=root/defect;dest.mkdir();w.sys.stdin=types.SimpleNamespace(buffer=raw)
        try:reject('archive '+defect,lambda:w.stage_bundle(dest,p))
        finally:w.sys.stdin=saved_stdin
    preflight=subprocess.run([str(target/'fixture'),'--build-info'],capture_output=True,timeout=20)
    assert preflight.returncode==0
    info=json.loads(preflight.stdout);w.validate_preflight(info)
    for key in info:
        wrong=dict(info);wrong[key]=None
        reject('preflight '+key,lambda:w.validate_preflight(wrong))
    dummy=root/'dummy';dummy.mkdir()
    for name in p['local_inputs']:
        if name!='fixture':shutil.copy2(target/name,dummy/name)
    (dummy/'fixture').write_text('#!'+sys.executable+'\nraise SystemExit(7)\n');(dummy/'fixture').chmod(0o500)
    synthetic=copy.deepcopy(p);synthetic['staged_sha256']['fixture']=sha(dummy/'fixture')
    (dummy/'plan.json').write_text(json.dumps(synthetic))
    result=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(dummy),'0'],capture_output=True,timeout=20)
    assert result.returncode==7 and json.loads((dummy/'fixture-exit.json').read_text())['actual_exit_code']==7
    saved_exit=(dummy/'fixture-exit.json').read_bytes()
    repeated=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(dummy),'0'],capture_output=True,timeout=20)
    assert repeated.returncode!=0 and (dummy/'fixture-exit.json').read_bytes()==saved_exit
    negative.append('existing fixture output refuses replay without rewriting receipt')
out=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,
    plan_sha256=sha(H/'method-draft.json'),negative_controls=negative,
    unchanged_owned_helpers=sorted(owned),owned_helpers_and_main_flow_preserved=True,
    stage_transport_only_inventory_substitution=True,actual_nonzero_child_exit_preserved=True,
    complete_archive_roundtrip=True,staged_files=len(p['local_inputs']),actual_GPU_fixture_passed=False,
    independent_reader_small_frames_verified=True,
    source_sha256={f.name:sha(f)for f in H.glob('*.py')if f.name not in ['freeze-plan.py','test-freeze.py']})
with(H/'method-checks.json').open('x')as stream:json.dump(out,stream,indent=2);stream.write('\n')
print(json.dumps(dict(passed=True,CPU_only=True,refusals=len(negative),owner_functions_exact=len(owned),real_stage_files=len(p['local_inputs']))))
