# SPDX-License-Identifier: MIT
"""Check report/export arithmetic using saved evidence,not new inference."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
commands=[]
for name in ('test-postprocess.py','test-publication.py','test-raw-publication.py'):
 argv=[sys.executable,'-B',str(H/name)]
 with (H/(name+'.log')).open('xb')as log:
  code=subprocess.run(argv,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=180).returncode
 commands.append(dict(argv=argv,actual_exit_code=code))
 (H/'postprocessing-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(name,code,flush=True)
 if code:
  print((H/(name+'.log')).read_text()[-3000:],flush=True);raise SystemExit(code)
result=dict(passed=True,GPU_used=False,new_model_requests=0,new_R641_performance_result=False,
 scope='Metric export,CSV/publication checking and raw event reader only; actual GPU/model gates stay frozen and independently required',
 source_sha256={name:hashlib.sha256((H/name).read_bytes()).hexdigest()for name in
  ('analyze-result.py','publish-result.py','verify-result.py','test-postprocess.py','test-publication.py','test-raw-publication.py')},
 actual_commands=commands)
(H/'postprocessing-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,actual_tests=3,GPU_used=False,performance_assessed=False)),flush=True)
