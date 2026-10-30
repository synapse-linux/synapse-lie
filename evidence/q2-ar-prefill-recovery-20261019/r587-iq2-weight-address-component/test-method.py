# SPDX-License-Identifier: MIT
"""Exercise every nested scope/alias and refusal without numerical GPU execution."""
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

H=Path(__file__).resolve().parent;R=H.parents[2];OLD=H.parent/'r536-iq2-feature-half-stage-component'
read=lambda path:json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def functions(path):return{n.name:ast.dump(n)for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}

assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
p=read(H/'method-draft.json');k=module('iq2_keeper',H/'window-runner.py');core=module('nested_scope_case',H/'core-case.py')
nested=module('original_nested_case',H/'nested-core-case.py');rejected=[]
def reject(name,call):
    try:call()
    except(AssertionError,RuntimeError,ValueError,KeyError,TypeError,FileExistsError):rejected.append(name)
    else:raise AssertionError('accepted '+name)

before,after=functions(OLD/'window-runner.py'),functions(H/'window-runner.py')
changed={n for n in before if before[n]!=after[n]}
assert before.keys()==after.keys()and changed=={'stage_bundle','validate_preflight','validate_scope','main'}
source=(H/'window-runner.py').read_text().replace("for name in p['fixture_names']:","for name in ('fixture',):")
source=source.replace("            validate_preflight(json.loads(check.stdout),name,p)","        info=json.loads((root/'fixture-preflight.log').read_text())\n        validate_preflight(info)")
main=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name=='main')
assert ast.dump(main)==before['main']
assert(H/'nested-core-case.py').read_bytes()==(OLD/'core-case.py').read_bytes()
assert(H/'nested-review.py').read_bytes()==(OLD/'review-root.py').read_bytes()
tree=ast.parse((H/'window-runner.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
fixed=ast.literal_eval(next(n.value for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets)))
k.validate_scope(p,method_only=True);reject('draft cannot admit',lambda:k.validate_scope(p))
for name in fixed:
    wrong=copy.deepcopy(p);wrong[name]=None;reject('scope '+name,lambda wrong=wrong:k.validate_scope(wrong,method_only=True))
for name in ['local_inputs','staged_sha256','staged_sizes']:
    wrong=copy.deepcopy(p);wrong[name]={};reject('inventory '+name,lambda wrong=wrong:k.validate_scope(wrong,method_only=True))
for name in p['fixture_names']:
    call=subprocess.run([str(R/p['local_inputs'][name]),'--build-info'],capture_output=True,timeout=20)
    assert call.returncode==0;k.validate_preflight(json.loads(call.stdout),name,p)
    for field,value in [('target','gfx1201'),('synthetic',1),('model_inference',True),('performance_assessed',True),('extra',1)]:
        bad=dict(json.loads(call.stdout),**{field:value});reject('preflight '+name+' '+field,lambda bad=bad,name=name:k.validate_preflight(bad,name,p))
with tempfile.TemporaryDirectory(prefix='CPU-IQ2-method-',dir=H)as directory:
    root=Path(directory);stage=root/'stage';stage.mkdir()
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w')as f:
        for name,path in p['local_inputs'].items():f.add(R/path,arcname=name,recursive=False)
    archive.seek(0);oldsys=k.sys
    k.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=archive));k.stage_bundle(stage,p);k.sys=oldsys
    assert all(sha(stage/name)==want for name,want in p['staged_sha256'].items())
    (stage/'plan.json').write_text(json.dumps(p))
    for index,spec in enumerate(p['case_specs']):
        actual,parent=core.prepare(stage,index,p);assert actual==spec
        if spec['mode']!='raw':
            child=p['child_plans'][spec['mode']];work,argv,env=nested.command(parent,spec['inner_index'],child)
            assert work.name==child['cases'][spec['inner_index']]
            assert parent.name==child['label']and work.parent.name==child['label']
            assert argv[-4:]==[str(work/'fixture'),'--profile'if spec['inner_index']>=2 else'--qualify',str(work/'arrays.bin.gz'),str(spec['inner_index']%2)]
            assert env['LIE_DIAG_CODEOBJECT_DIRECTORY']==str(work/'loaded-images')
            if spec['inner_index']>=2:assert argv[:7]==[p['profiler_path'],'--kernel-trace','--output-format','csv','--output-directory',str(work/'trace'),'--']
        else:assert parent.name=='raw'
    for mode in ['raw','global32','buffer32']:
        parent=stage/('raw'if mode=='raw'else p['child_plans'][mode]['label'])
        assert sha(parent/'plan.json')==p['child_plan_sha256'][mode]
        for alias,outer in p['inner_aliases'][mode].items():
            assert sha(parent/alias)==p['staged_sha256'][outer]
            assert(parent/alias).stat().st_ino==(stage/outer).stat().st_ino
    for index in [-1,True,9]:reject('bad case index '+str(index),lambda index=index:core.prepare(stage,index,p))
    for defect in ['missing','duplicate','unknown','traversal','symlink','hardlink','zero','size','hash']:
        data=io.BytesIO()
        with tarfile.open(fileobj=data,mode='w')as f:
            if defect!='missing':
                name='../escape'if defect=='traversal'else'unknown'if defect=='unknown'else'review.py';raw=(stage/'review.py').read_bytes()
                entry=tarfile.TarInfo(name);entry.size=len(raw)
                if defect in ['symlink','hardlink']:entry.type=tarfile.SYMTYPE if defect=='symlink'else tarfile.LNKTYPE;entry.linkname='/etc/passwd';entry.size=0
                if defect=='zero':entry.size=0;raw=b''
                if defect=='size':entry.size=1;raw=b'x'
                if defect=='hash':raw=bytes([raw[0]^1])+raw[1:]
                f.addfile(entry,io.BytesIO(raw)if entry.isfile()else None)
                if defect=='duplicate':f.add(stage/'review.py',arcname='review.py',recursive=False)
        data.seek(0);target=root/defect;target.mkdir();k.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=data))
        reject('stage '+defect,lambda:k.stage_bundle(target,p));k.sys=oldsys
    dummy=root/'failed';dummy.mkdir();bad=copy.deepcopy(p)
    for name,path in p['local_inputs'].items():
        if name=='fixture-raw':
            file=dummy/name;file.write_text('#!'+sys.executable+'\nraise SystemExit(7)\n');file.chmod(0o500)
        else:os.link(R/path,dummy/name)
    bad['child_plans']['raw']['staged_sha256']['fixture']=sha(dummy/'fixture-raw')
    bad['child_plan_sha256']['raw']=hashlib.sha256(core.packed(bad['child_plans']['raw'])).hexdigest()
    (dummy/'plan.json').write_text(json.dumps(bad))
    child=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(dummy),'0'],capture_output=True,timeout=20)
    assert child.returncode==7 and read(dummy/'raw/fixture-exit.json')['actual_exit_code']==7
external=(H/'external-check.py').read_text();assert external.count('/run/'+p['label'])==1
assert 'r585'not in external and 'r586'not in external
assert p['review_seconds']==1200 and "min(p['review_seconds'], int(deadline-time.monotonic()))"in(H/'window-runner.py').read_text()
out=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,admission=False,
    plan_sha256=sha(H/'method-draft.json'),negative_controls=rejected,staged_files=len(p['local_inputs']),
    complete_archive_roundtrip=True,all_nine_nested_scopes_and_alias_hashes_checked=True,
    original_nested_case_and_complete_oracles_byte_exact=True,main_ownership_normalized_exact=True,
    unchanged_owned_helpers=sorted(set(before)-changed),actual_nonzero_child_exit_preserved=True,
    external_checker_scope_path_bound=True,review_deadline_uses_frozen_value=True,
    numerical_CPU_fixtures_not_repeated=True,
    source_sha256={path.name:sha(path)for path in H.glob('*.py')if path.name not in ['freeze-plan.py','test-freeze.py']})
with(H/'method-checks.json').open('x')as f:f.write(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,refusals=len(rejected),nested_cases=9,original_oracles_unchanged=True)))
