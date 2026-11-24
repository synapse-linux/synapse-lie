# SPDX-License-Identifier: MIT
"""Read-only observer; never part of measured execution or ownership policy."""
import hashlib,json,subprocess,time
from pathlib import Path
H=Path(__file__).resolve().parent
p=json.loads((H/'window-plan.json').read_text())
want=(H/'window-plan.sha256').read_text().strip()
assert hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()==want
code=r'''from pathlib import Path
import json
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
a=json.loads((r/'admission.json').read_text());assert a['plan_sha256']==WANT
process=Path('/proc')/str(a['supervisor_pid'])/'stat'
supervisor_present=process.exists()and int(process.read_text().rsplit(') ',1)[1].split()[19])==a['supervisor_start_ticks']
j=[json.loads(x)for x in (r/'keeper-progress.jsonl').read_text().splitlines()]
completed=[x for x in j if x['event']=='case_complete']
cpu=[int(t.read_text())/1000 for d in Path('/sys/class/hwmon').glob('hwmon*')
 if (d/'name').read_text().strip()=='k10temp' for t in d.glob('temp*_input')]
print(json.dumps(dict(supervisor_present=supervisor_present,admission=a,completed_cases=len(completed),last_progress=j[-1],
 completed=completed,CPU_C=cpu,strong_exists=(r/'strong-closure.json').exists(),
 release_exists=(r/'release.json').exists())))
'''.replace('LABEL',repr(p['label'])).replace('WANT',repr(want))
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
 '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -']
c=subprocess.run(argv,input=code,text=True,capture_output=True,timeout=30)
record=dict(at_ns=time.time_ns(),actual_exit_code=c.returncode,stdout=c.stdout,stderr=c.stderr,
 observer_only=True,new_GPU_work=False)
(H/('observation-'+str(record['at_ns'])+'.json')).write_text(json.dumps(record,indent=2)+'\n')
assert c.returncode==0,c.stderr
d=json.loads(c.stdout);(H/'latest-observation.json').write_text(json.dumps(d,indent=2)+'\n')
print(json.dumps({k:d[k]for k in ('supervisor_present','admission','completed_cases','last_progress','CPU_C','strong_exists','release_exists')}))
