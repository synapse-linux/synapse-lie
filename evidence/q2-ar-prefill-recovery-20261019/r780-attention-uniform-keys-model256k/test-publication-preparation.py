# SPDX-License-Identifier: MIT
"""Validate publication mathematics and guards without reading active model results."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
rows=[]
for n in ['check-postprocessing.py','check-publication-guards.py','check-final-verifier.py']:
 p=subprocess.run([sys.executable,'-B',str(H/n)],capture_output=True,timeout=90)
 (H/(n+'.stdout')).write_bytes(p.stdout);(H/(n+'.stderr')).write_bytes(p.stderr)
 rows.append(dict(program=n,sha256=hashlib.sha256((H/n).read_bytes()).hexdigest(),actual_exit_code=p.returncode))
 (H/'publication-preparation-tests.json').write_text(json.dumps(dict(passed=all(x['actual_exit_code']==0 for x in rows),CPU_only=True,GPU_used=False,active_model_results_read=False,commands=rows),indent=2)+'\n')
 assert p.returncode==0,(n,p.stderr.decode(errors='replace'))
print(json.dumps(dict(passed=True,commands=len(rows),active_model_results_read=False,GPU_used=False)))
