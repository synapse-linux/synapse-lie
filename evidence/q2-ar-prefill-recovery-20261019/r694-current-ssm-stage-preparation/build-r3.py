# SPDX-License-Identifier: MIT
"""Local GPU-masked build and contract checks; no model or GPU execution."""
import hashlib,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/ssm-current-stages-r694'
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
commands=[]
def run(label,argv):
 with(H/(label+'.log')).open('xb')as out:
  code=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT).returncode
 commands.append(dict(label=label,argv=argv,actual_exit_code=code));(H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(json.dumps(commands[-1]),flush=True)
 if code:raise SystemExit(code)
run('configure-r3',['cmake','-G','Ninja','-S',str(R/'tools/qualification/ssm_current_stages'),'-B',str(B),'-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DPython3_EXECUTABLE=/usr/bin/python3','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'])
run('build-r3',['cmake','--build',str(B),'-j','1'])
run('CTest-r3',['ctest','--test-dir',str(B),'--output-on-failure','-j','1'])
obj=next(B.glob('CMakeFiles/ssm_current_stages.dir/**/*.hip.o'))
with obj.open('rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
out=dict(passed=True,GPU_used=False,model_inference=False,CPU_CTests=9,object=dict(path=str(obj.relative_to(R)),sha256=digest),commands=commands)
(H/'build-result.json').write_text(json.dumps(out,indent=2)+'\n')
