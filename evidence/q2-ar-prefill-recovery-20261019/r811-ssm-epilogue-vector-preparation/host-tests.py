# SPDX-License-Identifier: MIT
"""Actual C17 owner/C++20 enqueue checks; no HIP, model or GPU execution."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];Q=R/'tools/qualification'
mode=sys.argv[1];assert mode in ('normal','sanitized')
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
B=R/'build/ssm-epilogue-vector-host-r811';B.mkdir(parents=True,exist_ok=True)
commands=[]
def run(name,argv):
    with (H/(name+'.stdout')).open('xb')as out,(H/(name+'.stderr')).open('xb')as err:
        p=subprocess.run(argv,cwd=R,stdout=out,stderr=err,timeout=120)
    commands.append(dict(name=name,argv=argv,actual_exit_code=p.returncode))
    (H/('commands-'+mode+'.json')).write_text(json.dumps(commands,indent=2)+'\n')
    if p.returncode:raise SystemExit(p.returncode)
if mode=='normal':
    run('compose',['/usr/bin/python3','-B',str(Q/'ssm-epilogue-vector-compose.py'),str(B)])
    run('composition-tests',['/usr/bin/python3','-B',str(Q/'test-ssm-epilogue-vector-compose.py')])
flags=['-O2','-UNDEBUG','-Wall','-Wextra','-Werror'];link=[]
if mode=='sanitized':
    flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie']
    link=['-fsanitize=address,undefined','-no-pie']
    os.environ.update(ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
includes=['-I'+str(R/'include'),'-I'+str(Q),'-I'+str(B)]
objects=[]
for name in ('qwen_f16_projection','qwen_ssm_component'):
    obj=B/(name+'-'+mode+'.o');objects.append(str(obj))
    run('compile-'+name+'-'+mode,['/usr/bin/cc','-std=c17',*flags,*includes,
         '-c',str(R/'src/models'/(name+'.c')),'-o',str(obj)])
entry=B/('entry-'+mode)
run('compile-entry-'+mode,['/usr/bin/c++','-std=c++20',*flags,*includes,
    str(B/'test-entry.cpp'),*objects,*link,'-o',str(entry)])
run('run-entry-'+mode,[str(entry)])
(H/('host-'+mode+'.json')).write_text(json.dumps(dict(passed=True,
    mode=mode,actual_programs_run=1,commands=commands,C17_and_CXX20=True,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    GPU_used=False,HIP_compiled=False,numerical_GPU_qualified=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,mode=mode,GPU_used=False,actual_programs_run=1)))
