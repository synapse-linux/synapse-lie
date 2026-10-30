# SPDX-License-Identifier: MIT
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-ssm-input-buffer-r614'
commands=[]
for label,argv in [('build',['cmake','--build',str(B),'--parallel','2']),('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure'])]:
 with(H/('final-'+label+'.log')).open('xb')as f:p=subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,timeout=900)
 commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode));(H/'final-build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 if p.returncode:raise SystemExit(p.returncode)
obj=next(B.glob('CMakeFiles/ssm_input_buffer.dir/**/*.hip.o'))
p=json.loads((H/'build-result.json').read_text());p['object']['sha256']=hashlib.sha256(obj.read_bytes()).hexdigest();p['commands']=commands;p['actual_device_and_CPU_helpers_shared']=True
(H/'build-result.json').write_text(json.dumps(p,indent=2)+'\n')
