# SPDX-License-Identifier: MIT
"""Test the actual shared model entry and C17 source-address policy without GPU."""
import json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-ssm-q8-buffer-normal-r584'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
B.mkdir(exist_ok=False);commands=[]
for name,argv in [('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/ssm_q8_buffer_model'),'-B',str(B/'host'),'-DCMAKE_BUILD_TYPE=RelWithDebInfo']),
    ('build',['cmake','--build',str(B/'host'),'--parallel','2']),('CTest',['ctest','--test-dir',str(B/'host'),'-V','--output-on-failure'])]:
    with (H/(name+'.log')).open('xb') as log:p=subprocess.run(argv,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    commands.append(dict(label=name,argv=argv,actual_exit_code=p.returncode));(H/'host-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(name,p.returncode,flush=True)
    if p.returncode:raise SystemExit(p.returncode)
