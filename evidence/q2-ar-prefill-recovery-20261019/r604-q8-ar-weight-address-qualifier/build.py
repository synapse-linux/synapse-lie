# SPDX-License-Identifier: MIT
"""Build qualifiers around the immutable numerical object; never recompile it."""
import hashlib,json,subprocess,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-q8-ar-weight-address-qualifier-r604'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=json.loads((H.parent/'r603-q8-ar-weight-address-preparation/ISA-audit.json').read_text())
obj=R/p['numerical_object']['path'];assert sha(obj)==p['numerical_object']['sha256']
commands=[['cmake','-S',str(R/'tools/qualification/q8_ar_weight_address_component'),'-B',str(B),
    '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DLIE_VECTOR_OBJECT='+str(obj),'-DLIE_Q8_AR_WEIGHT_ADDRESS_SYMBOL='+p['candidate_symbol'],'-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3'],
    ['cmake','--build',str(B),'--parallel','2']]
rows=[]
for i,cmd in enumerate(commands):
    start=time.monotonic()
    with (H/f'build-{i}.log').open('wb')as f:child=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT)
    rows.append(dict(argv=cmd,actual_exit_code=child.returncode,elapsed_s=time.monotonic()-start))
    (H/'build-commands.json').write_text(json.dumps(rows,indent=2)+'\n')
    if child.returncode:raise SystemExit(child.returncode)
assert sha(obj)==p['numerical_object']['sha256']
print(json.dumps(dict(passed=True,GPU_used=False,numerical_object_unchanged=True,build=str(B.relative_to(R)))))
