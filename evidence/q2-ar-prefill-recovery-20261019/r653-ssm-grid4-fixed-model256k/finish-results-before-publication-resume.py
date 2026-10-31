# SPDX-License-Identifier: MIT
"""Bounded sequential CPU analysis/publication; preserve actual child exits."""
import json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
rows=[]
for name in ['analyze-result.py','context-orders.py','publish-result.py','verify-publication.py']:
    with (H/(name+'.stdout.log')).open('xb') as out,(H/(name+'.stderr.log')).open('xb') as err:
        code=subprocess.run([sys.executable,'-B',str(H/name)],cwd=R,stdout=out,stderr=err,timeout=120).returncode
    rows.append(dict(script=name,actual_exit_code=code));(H/'finish-results.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows[-1]),flush=True)
    if code:
        print((H/(name+'.stderr.log')).read_text(),flush=True);raise SystemExit(code)
