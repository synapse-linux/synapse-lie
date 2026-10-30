# SPDX-License-Identifier: MIT
import json,subprocess
from pathlib import Path
R=Path.cwd();H=R/'evidence/q2-ar-prefill-recovery-20261019/r617-ssm-stage-intake';B=R/'build/q2-ssm-q8-token-buffer-r616'
steps=[('build-layout',['cmake','--build',str(B),'--parallel','2','--target','ssm-q8-token-buffer-layout-normal','ssm-q8-token-buffer-layout-sanitized']),('layout-CTest',['ctest','--test-dir',str(B),'-R','ssm-q8-token-buffer-layout-','-V','--output-on-failure'])]
results=[]
for label,argv in steps:
 with (H/(label+'.log')).open('xb')as log:p=subprocess.run(argv,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=300)
 results.append(dict(label=label,argv=argv,actual_exit_code=p.returncode));(H/'commands.json').write_text(json.dumps(results,indent=2)+'\n');print(label,p.returncode,flush=True)
 if p.returncode:raise SystemExit(p.returncode)
