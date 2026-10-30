# SPDX-License-Identifier: MIT
"""CPU-only rejection of false success and incomplete failed-attempt retirement."""
import copy,importlib.util,json
from pathlib import Path
from unittest.mock import patch
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('closed_failure',H/'freeze-plan.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
p=m.local_ready();prior,verified=m.closed_predecessor(p)
read=m.read;refused=[]
changes=[('verification.json','passed',True),('verification.json','full_array_CPU_replay',True),
 ('verification.json','external_passed',False),('verification.json','actual_launch_exit',0),
 ('external-check.json','scans',[]),('actual-window-driver-result.json','timeout',True),
 ('release.json','future_grant',True),('strong-closure.json','commands',[])]
for name,key,value in changes:
 def wrong(path,name=name,key=key,value=value):
  v=read(path)
  if Path(path).name==name:v=copy.deepcopy(v);v[key]=value
  return v
 with patch.object(m,'read',wrong):
  try:m.closed_predecessor(p)
  except AssertionError:refused.append(name+'.'+key)
  else:raise AssertionError('Accepted false failure/retirement identity')
assert len(refused)==8
out=dict(passed=True,CPU_only=True,GPU_used=False,closed_failed_predecessor=prior['label'],workload_passed=verified['passed'],negative_controls=refused)
(H/'failed-predecessor-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
