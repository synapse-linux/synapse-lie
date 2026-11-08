# SPDX-License-Identifier: MIT
import json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent
rows=[]
for name in ['test-normal-method.py','test-build-method.py']:
 result=subprocess.run([sys.executable,'-B',str(H/name)],capture_output=True)
 (H/(name+'.stdout')).write_bytes(result.stdout);(H/(name+'.stderr')).write_bytes(result.stderr)
 rows.append(dict(script=name,actual_exit_code=result.returncode))
 if result.returncode:break
out=dict(passed=len(rows)==2 and all(x['actual_exit_code']==0 for x in rows),commands=rows,GPU_used=False,remote_access=False,future_grant=False)
(H/'method-suite-result.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
raise SystemExit(0 if out['passed']else 1)
