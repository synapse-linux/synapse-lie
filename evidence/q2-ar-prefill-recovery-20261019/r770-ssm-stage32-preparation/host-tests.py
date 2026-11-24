# SPDX-License-Identifier: MIT
"""Execute real C17 coordinate/owner and C++20 complete-entry tests; no GPU use."""
import hashlib, json, os
from pathlib import Path
import subprocess, sys

H = Path(__file__).resolve().parent
R = H.parents[2]
Q, B = R / 'tools/qualification', R / 'build/ssm-stage32-host-r770'
mode = sys.argv[1]
assert mode in ('normal','sanitized')
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
commands = []
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(name, argv):
    with (H/(name+'.stdout')).open('xb') as out, (H/(name+'.stderr')).open('xb') as err:
        x = subprocess.run(argv,cwd=R,stdout=out,stderr=err,timeout=120)
    commands.append(dict(name=name,argv=argv,actual_exit_code=x.returncode))
    (H/('commands-'+mode+'.json')).write_text(json.dumps(commands,indent=2)+'\n')
    if x.returncode: raise SystemExit(x.returncode)


if mode == 'normal':
    run('compose',['/usr/bin/python3','-B',str(Q/'ssm-stage32-compose.py'),str(B)])
    for n in ('test-ssm-stage32-compose.py','test-ssm-stage32-audit.py','test-ssm-stage32-qualification.py'):
        run(n,['/usr/bin/python3','-B',str(Q/n)])
flags = ['-O2','-UNDEBUG','-Wall','-Wextra','-Werror']
link = []
if mode == 'sanitized':
    flags += ['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie']
    link = ['-fsanitize=address,undefined','-no-pie']
    os.environ.update(ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
includes = ['-I'+str(R/'include'),'-I'+str(Q),'-I'+str(B)]
address = B/('address-'+mode)
run('compile-address-'+mode,['/usr/bin/cc','-std=c17',*flags,*includes,
    str(Q/'test-ssm-stage32-address.c'),*link,'-o',str(address)])
run('run-address-'+mode,[str(address)])
objects = []
for name in ('qwen_f16_projection','qwen_ssm_component'):
    obj = B/(name+'-'+mode+'.o'); objects.append(str(obj))
    run('compile-'+name+'-'+mode,['/usr/bin/cc','-std=c17',*flags,*includes,
        '-c',str(R/'src/models'/(name+'.c')),'-o',str(obj)])
entry = B/('entry-'+mode)
run('compile-entry-'+mode,['/usr/bin/c++','-std=c++20',*flags,*includes,
    str(B/'test-entry.cpp'),*objects,*link,'-o',str(entry)])
run('run-entry-'+mode,[str(entry)])
out = dict(passed=True,actual_test_mode=mode,actual_programs_run=2,C17_and_CXX20=True,
    GPU_used=False,HIP_compiled=False,GPU_numerics_qualified=False,commands=commands,
    source_sha256={str(p.relative_to(R)):sha(p) for pattern in ('ssm-stage32*','test-ssm-stage32*')
        for p in Q.glob(pattern) if p.is_file()})
(H/('host-'+mode+'.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,mode=mode,actual_programs_run=2,GPU_used=False)))
