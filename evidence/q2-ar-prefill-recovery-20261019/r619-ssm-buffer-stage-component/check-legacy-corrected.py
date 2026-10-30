# SPDX-License-Identifier: MIT
"""The shared harness must still compile in its original legacy stage mode."""
import json,shlex,subprocess
from pathlib import Path
R=Path.cwd();H=R/'evidence/q2-ar-prefill-recovery-20261019/r619-ssm-buffer-stage-component'
B=R/'build/q2-ssm-buffer-stages-qualifier-r619';source=R/'tools/qualification/ssm-wave16-gpu.cpp'
r=next(x for x in json.loads((B/'compile_commands.json').read_text())if Path(x['file'])==source)
args=shlex.split(r['command']);clean=[];i=0
while i<len(args):
 if args[i]in('-o','-MF','-MT','-MQ'):i+=2;continue
 if args[i]in('-c','-MD','-MMD')or args[i]=='-DLIE_SSM_BUFFER_STAGES_COMPARISON=1':i+=1;continue
 clean.append(args[i]);i+=1
clean+=['-DLIE_QWEN_SSM_STAGE_DIAGNOSTIC=1','-fsyntax-only']
p=subprocess.run(clean,cwd=r['directory'],capture_output=True,timeout=120)
(H/'legacy-harness.stdout').write_bytes(p.stdout);(H/'legacy-harness.stderr').write_bytes(p.stderr)
(H/'legacy-harness-check.json').write_text(json.dumps(dict(actual_exit_code=p.returncode,passed=p.returncode==0,GPU_used=False,compile_only=True,argv=clean),indent=2)+'\n')
print(json.dumps(dict(passed=p.returncode==0,actual_exit_code=p.returncode,GPU_used=False)))
raise SystemExit(p.returncode)
