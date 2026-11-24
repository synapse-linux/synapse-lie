# SPDX-License-Identifier: MIT
"""Build once and run CPU-only entry/ownership gates for the private SSM tile."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

R=Path(__file__).resolve().parents[2]
H=R/'evidence/q2-ar-prefill-recovery-20261019/r614-ssm-input-buffer-preparation'
B=R/'build/q2-ssm-input-buffer-r614'
assert all(os.environ.get(k)=='-1' for k in
           ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
commands=[]
steps=[('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/ssm_input_buffer'),
    '-B',str(B),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3']),
    ('build',['cmake','--build',str(B),'--parallel','2']),
    ('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure'])]
for label,argv in steps:
    with (H/(label+'.log')).open('xb') as log:
        result=subprocess.run(argv,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=900)
    commands.append(dict(label=label,argv=argv,actual_exit_code=result.returncode))
    (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,result.returncode,flush=True)
    if result.returncode:raise SystemExit(result.returncode)
obj=next(B.glob('CMakeFiles/ssm_input_buffer.dir/**/*.hip.o'))
with obj.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
(H/'build-result.json').write_text(json.dumps(dict(passed=True,GPU_used=False,
    object=dict(path=str(obj.relative_to(R)),sha256=digest),CPU_CTests=5,
    numerical_GPU_qualified=False,performance_assessed=False,
    normal_default_changed=False,commands=commands),indent=2)+'\n')
