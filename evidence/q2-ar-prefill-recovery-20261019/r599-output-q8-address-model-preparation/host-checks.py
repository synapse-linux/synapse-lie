# SPDX-License-Identifier: MIT
import json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-output-q8-address-model-r599'
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
commands=[]
for label,args in [
 ('configure',['cmake','-G','Ninja','-S',R/'tools/qualification/output_q8_address_model','-B',B/'host','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']),
 ('build',['cmake','--build',B/'host','--parallel','2']),
 ('CTest',['ctest','--test-dir',B/'host','--output-on-failure','-j','1'])]:
 args=list(map(str,args))
 with(H/(label+'.log')).open('xb')as out:code=subprocess.run(args,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=240).returncode
 commands.append(dict(label=label,argv=args,actual_exit_code=code));(H/'host-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,code,flush=True)
 if code:raise SystemExit(code)
