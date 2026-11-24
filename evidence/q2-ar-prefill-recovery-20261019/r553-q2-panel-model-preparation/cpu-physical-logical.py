# SPDX-License-Identifier: MIT
import json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-panel-model-tests-r553'
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
commands=[]
for label,argv in [('configure',['cmake','-G','Ninja','-S','tools/qualification/q2_panel_model','-B',str(B),'-DCMAKE_BUILD_TYPE=Debug']),('build',['cmake','--build',str(B),'--parallel','2']),('ctest',['ctest','--test-dir',str(B),'--output-on-failure','--parallel','1'])]:
 with(H/('physical-logical-'+label+'.log')).open('x')as log:p=subprocess.run(argv,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=300)
 commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode));(H/'physical-logical-CPU-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,p.returncode,flush=True)
 if p.returncode:raise SystemExit(p.returncode)
