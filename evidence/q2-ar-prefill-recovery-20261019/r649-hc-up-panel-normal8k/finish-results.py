# SPDX-License-Identifier: MIT
"""Sequential CPU-only publication; stop and preserve the first actual failure."""
import json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent
steps=[]
for name in ['analyze-result.py','publish-result.py','verify-publication.py','record-delivery.py']:
 run=subprocess.run([sys.executable,'-B',str(H/name)],capture_output=True,text=True)
 (H/(name+'.stdout.log')).write_text(run.stdout)
 (H/(name+'.stderr.log')).write_text(run.stderr)
 steps.append(dict(script=name,actual_exit_code=run.returncode))
 (H/'finish-results.json').write_text(json.dumps(dict(steps=steps,passed=all(x['actual_exit_code']==0 for x in steps),CPU_only=True,new_GPU_work=False),indent=2)+'\n')
 print(json.dumps(steps[-1]),flush=True)
 if run.returncode:print(run.stderr,flush=True);raise SystemExit(run.returncode)
