# SPDX-License-Identifier: MIT
"""Read only the admitted run's metadata; never start or restart a workload."""
import datetime
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
p=json.loads((H/'window-plan.json').read_text())
source='''import json,os
from pathlib import Path
r=Path(BASE)
a=json.loads((r/'admission.json').read_text())
j=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]
pid=a['supervisor_pid'];stat=Path('/proc')/str(pid)/'stat'
actual_start=int(stat.read_text().rsplit(') ',1)[1].split()[19]) if stat.exists() else None
released=(r/'release.json').exists()
if not released:assert actual_start==a['supervisor_start_ticks']
profiles=[]
for event in j:
 if event.get('event')=='case_complete' and event['index']<2 and event['actual_exit_code']==0:
  q=json.loads((r/(str(event['index'])+'-'+event['case']+'-case-review.json')).read_text())
  profiles.append({k:q[k]for k in ('case','depth','candidate','actual_prefill_chunks','target_calls','actual_CU_mode_calls','reached_shape_calls')})
print(json.dumps(dict(admission=a,progress=j,release_exists=(r/'release.json').exists(),
 supervisor_actual_start_ticks=actual_start,supervisor_identity_matches=actual_start==a['supervisor_start_ticks'],
 completed_profile_proofs=profiles,
 KFD_PIDs=sorted(x.name for x in Path('/sys/class/kfd/kfd/proc').iterdir()))))
'''.replace('BASE',repr('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']))
result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
    '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],
    input=source,text=True,capture_output=True,timeout=30)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out=dict(observed_at=stamp,actual_exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr,
         workload_started_or_restarted=False,read_only=True)
if result.returncode==0:out['observed']=json.loads(result.stdout)
(H/('observation-'+stamp+'.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
raise SystemExit(result.returncode)
