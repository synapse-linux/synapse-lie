# SPDX-License-Identifier: MIT
import json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-ssm-lds-colour-host-r622'
commands=[]
for label,argv in [('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/ssm_tap_cache_model'),'-B',str(B),'-DCMAKE_BUILD_TYPE=Release']),('build',['cmake','--build',str(B),'--parallel','2']),('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure'])]:
 with(H/(label+'.log')).open('xb')as f:code=subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,timeout=600).returncode
 commands.append(dict(label=label,argv=argv,actual_exit_code=code));(H/'host-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,code,flush=True)
 if code:raise SystemExit(code)
