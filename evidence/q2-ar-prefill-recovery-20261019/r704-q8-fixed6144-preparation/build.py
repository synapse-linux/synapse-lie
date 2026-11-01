# SPDX-License-Identifier: MIT
"""Build fixed6144 and retained control locally with GPU visibility masked."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
B=R/'build/q8-fixed6144-r704'
commands=[['cmake','-G','Ninja','-S',str(R/'tools/qualification/q8_fixed6144'),'-B',str(B),
 '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'],
 ['cmake','--build',str(B),'-j','1'],['ctest','--test-dir',str(B),'--output-on-failure','-j','1']]
records=[]
prefix=sys.argv[1]+'-' if len(sys.argv)==2 else ''
for i,cmd in enumerate(commands):
 with (H/f'{prefix}build-{i}.log').open('xb')as log: p=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT)
 records.append(dict(argv=cmd,actual_exit_code=p.returncode))
 (H/(prefix+'build-commands.json')).write_text(json.dumps(records,indent=2)+'\n')
 if p.returncode:raise SystemExit(p.returncode)
objects={}
for role in ['original','fixed6144']:
 found=list((B/'CMakeFiles'/('q8_'+role+'.dir')).rglob('*.hip.o'));assert len(found)==1
 objects[role]=dict(path=str(found[0].relative_to(R)),sha256=hashlib.sha256(found[0].read_bytes()).hexdigest())
(H/'build-result.json').write_text(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=6,objects=objects),indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=6,objects=objects)))
