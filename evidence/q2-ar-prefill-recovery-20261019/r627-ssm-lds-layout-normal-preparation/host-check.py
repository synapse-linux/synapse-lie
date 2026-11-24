# SPDX-License-Identifier: MIT
"""Run focused normal-delivery source/caller tests without GPU/model access."""
from pathlib import Path
import json
import os
import subprocess
import sys

here=Path(__file__).resolve().parent;root=here.parents[2]
build=root/'build/q2-ssm-lds-layout-normal-r627/host'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
commands=[]
jobs=[('configure',['cmake','-G','Ninja','-S',str(root/'tools/qualification/ssm_q8_buffer_model'),'-B',str(build)]),
      ('build',['cmake','--build',str(build),'--parallel','2']),
      ('ctest',['ctest','--test-dir',str(build),'--output-on-failure','-j','2']),
      ('composition',[sys.executable,'-B',str(root/'tools/qualification/test-ssm-lds-colour-compose.py')]),
      ('build-binding',[sys.executable,'-B',str(root/'tests/test_ssm_lds_build_binding.py'),str(build.parent/'source-binding')])]
for name,args in jobs:
    with (here/(name+'.log')).open('xb') as log:
        p=subprocess.run(args,cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    commands.append(dict(case=name,argv=args,actual_exit_code=p.returncode))
    (here/'host-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(commands[-1]),flush=True)
    if p.returncode:raise SystemExit(p.returncode)
print(json.dumps(dict(passed=True,GPU_used=False,model_inference=False,commands=len(commands))),flush=True)
