# SPDX-License-Identifier: MIT
"""Build the matched native-ABI SSM address variants without a GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys

R=Path(__file__).resolve().parents[2]
H=R/'evidence/q2-ar-prefill-recovery-20261019/r576-ssm-q8-native-address-preparation'
B=R/'build/q2-ssm-q8-native-address-r576'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
resume=sys.argv[1:]==['--resume-build']
assert not sys.argv[1:] or resume
commands=json.loads((H/'first-build-commands.json').read_bytes()) if resume else []
if resume:
  assert [(r['label'],r['actual_exit_code']) for r in commands]==[('configure',0),('build',1)]
  assert not (H/'CTest.log').exists()
steps=[
    ('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/ssm_q8_native_address'),
        '-B',str(B),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
        '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']),
    ('build',['cmake','--build',str(B),'--parallel','2']),
    ('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure']),
    ('audit',[sys.executable,'-B',str(R/'tools/qualification/ssm-q8-native-address-audit.py')])]
if resume:steps=[('build-corrected',steps[1][1])]+steps[2:]
for label,argv in steps:
  with (H/(label+'.log')).open('xb') as log:
    result=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,cwd=R,timeout=600)
  commands.append(dict(label=label,argv=argv,actual_exit_code=result.returncode))
  (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
  print(label,result.returncode,flush=True)
  if result.returncode:raise SystemExit(result.returncode)
