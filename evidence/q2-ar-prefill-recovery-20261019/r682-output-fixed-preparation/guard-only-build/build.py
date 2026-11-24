# SPDX-License-Identifier: MIT
"""GPU-masked local native/shape/full-tile HIP build and actual CPU tests."""
import hashlib,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/output-fixed-r682-r2'
assert all(os.environ.get(k)=='-1'for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
closed=json.loads((H.parent/'r680-hc-down-packed-component/window-plan.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for n,want in closed['source_sha256'].items():assert sha(R/n)==want,n
commands=[]
for label,cmd in [('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/output_fixed'),'-B',str(B),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3']),
 ('build',['cmake','--build',str(B),'-j','1']),('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure','-j','1'])]:
 with(H/(label+'.log')).open('xb')as out:q=subprocess.run(cmd,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=900)
 commands.append(dict(label=label,argv=cmd,actual_exit_code=q.returncode));(H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,q.returncode,flush=True)
 if q.returncode:raise SystemExit(q.returncode)
obj,=B.glob('CMakeFiles/output_fixed.dir/**/*.hip.o')
r=dict(passed=True,GPU_used=False,CPU_CTests=4,object=dict(path=str(obj.relative_to(R)),sha256=sha(obj)),commands=commands,
 normal_default_changed=False,numerical_GPU_qualified=False,model_PP_TG_measured=False)
(H/'build-result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=4)))
