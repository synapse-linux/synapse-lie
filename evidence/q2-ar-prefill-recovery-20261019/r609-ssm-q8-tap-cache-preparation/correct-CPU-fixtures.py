# SPDX-License-Identifier: MIT
"""Correct the disjoint fake spans and repeat CPU gates; keep the HIP object."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-ssm-q8-tap-cache-r609'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
before=json.loads((H/'numerical-object-before-CPU-correction.json').read_bytes());obj=R/before['path']
assert sha(obj)==before['sha256']
commands=json.loads((H/'first-commands.json').read_bytes())
assert [x['actual_exit_code']for x in commands]==[0,0,8]
for label,args in [('build-CPU-corrected',['cmake','--build',str(B),'--parallel','2','--target',
    'ssm-q8-tap-cache-entry-normal','ssm-q8-tap-cache-entry-sanitized',
    'ssm-q8-tap-cache-layout-normal','ssm-q8-tap-cache-layout-sanitized']),
    ('CTest-corrected',['ctest','--test-dir',str(B),'-V','--output-on-failure'])]:
    with(H/(label+'.log')).open('xb')as out:
        call=subprocess.run(args,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=300)
    commands.append(dict(label=label,argv=args,actual_exit_code=call.returncode))
    (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,call.returncode,flush=True)
    if call.returncode:raise SystemExit(call.returncode)
assert sha(obj)==before['sha256']
(H/'CTest.log').write_bytes((H/'CTest-corrected.log').read_bytes())
(H/'build-result.json').write_text(json.dumps(dict(passed=True,GPU_used=False,object=before,
    CPU_CTests=4,CPU_fixture_alias_failure_retained=True,numerical_object_recompiled=False,
    numerical_GPU_qualified=False,performance_assessed=False,normal_default_changed=False,
    commands=commands),indent=2)+'\n')
