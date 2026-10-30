# SPDX-License-Identifier: MIT
import json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-code-model-tests-r632'
assert all(os.environ.get(k)=='-1' for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
records=[]
for label,args in [('configure',['cmake','-G','Ninja','-S','tools/qualification/q2_code_model','-B',str(B),'-DCMAKE_BUILD_TYPE=Release']),('build',['cmake','--build',str(B),'--parallel','2']),('ctest',['ctest','--test-dir',str(B),'--output-on-failure','--parallel','1','--output-junit',str(H/'CTest.xml')])]:
 with (H/(label+'.log')).open('xb') as f:code=subprocess.run(args,cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=600).returncode
 records.append(dict(label=label,argv=args,actual_exit_code=code));(H/'CPU-commands.json').write_text(json.dumps(records,indent=2)+'\n')
 print(label,code,flush=True)
 if code:raise SystemExit(code)
