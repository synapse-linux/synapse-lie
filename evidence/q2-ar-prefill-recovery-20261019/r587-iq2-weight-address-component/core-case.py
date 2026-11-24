# SPDX-License-Identifier: MIT
"""Bind one raw or unchanged nested IQ2 fixture to its frozen scope."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

def packed(value):return (json.dumps(value,sort_keys=True,indent=2)+'\n').encode()

def prepare(root,index,p):
    assert type(index)is int and 0<=index<len(p['case_specs'])
    spec=p['case_specs'][index];assert p['cases'][index]==spec['name']
    mode=spec['mode'];parent=root/('raw'if mode=='raw'else p['child_plans'][mode]['label'])
    raw=packed(p['child_plans'][mode]);assert hashlib.sha256(raw).hexdigest()==p['child_plan_sha256'][mode]
    if not parent.exists():
        parent.mkdir(mode=0o700)
        with(parent/'plan.json').open('xb')as f:f.write(raw)
        for name,source in p['inner_aliases'][mode].items():os.link(root/source,parent/name,follow_symlinks=False)
    assert(parent/'plan.json').read_bytes()==raw
    for name,want in p['child_plans'][mode]['staged_sha256'].items():
        with(parent/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==want,name
    return spec,parent

def main():
    root=Path(sys.argv[1]);index=int(sys.argv[2]);p=json.loads((root/'plan.json').read_bytes())
    spec,parent=prepare(root,index,p)
    if spec['mode']!='raw':
        return subprocess.run([sys.executable,'-B',str(root/'nested-core-case.py'),str(parent),str(spec['inner_index'])]).returncode
    images=parent/'loaded-images';images.mkdir()
    for role in ['parent','candidate']:shutil.copyfile(parent/('expected-'+role+'.hsaco'),images/('expected-'+role+'.hsaco'))
    env={k:v for k,v in os.environ.items()if not k.startswith(('LIE_','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))}
    env.update(LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LIE_DIAG_CODEOBJECT_DIRECTORY=str(images))
    argv=[str(parent/'fixture'),'--qualify',str(parent/'arrays.bin.gz')]
    code=1;error=None
    try:
        with(parent/'fixture.jsonl').open('xb')as out,(parent/'fixture.stderr').open('xb')as err:
            code=subprocess.run(argv,env=env,stdout=out,stderr=err,timeout=p['case_seconds']['raw']-10).returncode
    except subprocess.TimeoutExpired as exc:code=124;error=repr(exc)
    except BaseException as exc:code=1;error=repr(exc)
    with(parent/'fixture-exit.json').open('x')as f:f.write(json.dumps(dict(actual_exit_code=code,error=error,argv=argv))+'\n')
    return code

if __name__=='__main__':raise SystemExit(main())
