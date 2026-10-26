# SPDX-License-Identifier: MIT
"""Bounded CPU-only method checks; retain every actual command exit code."""
import datetime,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
records=[]
for name in ['test-profile-method.py','test-method.py']:
 with (H/(name+'.log')).open('x')as log:
  q=subprocess.run(['python3','-B',str(H/name)],stdout=log,stderr=subprocess.STDOUT,timeout=1050)
 records.append(dict(command=['python3','-B',str(H/name)],actual_exit_code=q.returncode,ended_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 (H/'CPU-commands.json').write_text(json.dumps(records,indent=2)+'\n')
 if q.returncode:raise SystemExit(q.returncode)
print(json.dumps(dict(passed=True,commands=len(records),GPU_used=False)),flush=True)
