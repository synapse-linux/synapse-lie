# SPDX-License-Identifier: MIT
"""Masked local build of both exact-parent and private Q8 objects plus CTests."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
B=R/'build/q8-paired-transport-r667'
commands=[['cmake','-G','Ninja','-S',str(R/'tools/qualification/q8_k_paired_transport'),'-B',str(B),
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DPython3_EXECUTABLE=/usr/bin/python3','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'],
    ['cmake','--build',str(B),'-j','1'],['ctest','--test-dir',str(B),'--output-on-failure','-j','1']]
records=[]
prefix=sys.argv[1]+'-' if len(sys.argv)==2 else ''
for i,cmd in enumerate(commands):
    with(H/f'{prefix}build-{i}.log').open('xb')as log:p=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT)
    records.append(dict(argv=cmd,actual_exit_code=p.returncode))
    (H/f'{prefix}build-commands.json').write_text(json.dumps(records,indent=2)+'\n')
    if p.returncode:raise SystemExit(p.returncode)
objects={}
for role in ['original','paired_transport']:
    hits=list((B/'CMakeFiles'/('q8_'+role+'.dir')).rglob('*.hip.o'));assert len(hits)==1
    obj=hits[0];objects[role]=dict(path=str(obj.relative_to(R)),sha256=hashlib.sha256(obj.read_bytes()).hexdigest())
(H/'build-result.json').write_text(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=5,objects=objects,commands=records),indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=5,objects=objects)))
