# SPDX-License-Identifier: MIT
import hashlib,json,os,subprocess
from pathlib import Path
R=Path.cwd();H=R/'evidence/q2-ar-prefill-recovery-20261019/r617-ssm-stage-intake'
B=R/'build/q2-ssm-buffer-stages-r617'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
steps=[('external-configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/ssm_buffer_stages'),'-B',str(B),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3']),('external-build',['cmake','--build',str(B),'--parallel','2']),('external-CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure'])]
commands=[]
for label,argv in steps:
 with (H/(label+'.log')).open('xb') as log:r=subprocess.run(argv,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=900)
 commands.append(dict(label=label,argv=argv,actual_exit_code=r.returncode));(H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n');print(label,r.returncode,flush=True)
 if r.returncode:raise SystemExit(r.returncode)
obj=next(B.glob('CMakeFiles/ssm_buffer_stages.dir/**/*.hip.o'))
(H/'build-result.json').write_text(json.dumps(dict(passed=True,GPU_used=False,object=dict(path=str(obj.relative_to(R)),sha256=hashlib.sha256(obj.read_bytes()).hexdigest()),CPU_CTests=5,numerical_GPU_qualified=False,performance_assessed=False,commands=commands),indent=2)+'\n')
