# SPDX-License-Identifier: MIT
"""Local GPU-masked source preparation; stop on the first actual command failure."""
import hashlib,json,subprocess,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-q8-ar-weight-address-r603'
commands=[['cmake','-S',str(R/'tools/qualification/q8_ar_weight_address'),'-B',str(B),
    '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'],
    ['cmake','--build',str(B),'--parallel','2']]
rows=[]
for i,cmd in enumerate(commands):
    start=time.monotonic()
    with (H/f'build-{i}.log').open('wb')as log:
        child=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT)
    rows.append(dict(argv=cmd,actual_exit_code=child.returncode,elapsed_s=time.monotonic()-start))
    (H/'build-commands.json').write_text(json.dumps(rows,indent=2)+'\n')
    if child.returncode:raise SystemExit(child.returncode)
print(json.dumps(dict(passed=True,GPU_used=False,local_build=True,commands=len(rows),build=str(B.relative_to(R)))))
