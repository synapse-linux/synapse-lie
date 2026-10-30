# SPDX-License-Identifier: MIT
"""Read bounded progress and exact identity of the already admitted IQ2 keeper."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent
p=json.loads((H/'window-plan.json').read_bytes());want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
code='''from pathlib import Path
import hashlib,json,signal
signal.alarm(25)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==WANT
a=json.loads((r/'admission.json').read_text())if(r/'admission.json').exists()else None
status=[]
for index,name in enumerate(CASES):
 f=r/(f'case-{index}-{name}.usage.json')
 if f.exists():status.append(dict(index=index,case=name,usage=json.loads(f.read_text())))
release=json.loads((r/'release.json').read_text())if(r/'release.json').exists()else None
live=False
if a:
 f=Path('/proc')/str(a['supervisor_pid'])/'stat'
 live=f.exists()and int(f.read_text().rsplit(') ',1)[1].split()[19])==a['supervisor_start_ticks']
print(json.dumps(dict(admission=a,supervisor_identity_live=live,completed=status,
 current_case=CASES[len(status)]if len(status)<len(CASES)else None,
 release=release,release_sha256=hashlib.sha256((r/'release.json').read_bytes()).hexdigest()if release else None,
 kfd=[x.name for x in Path('/sys/class/kfd/kfd/proc').iterdir()],strong_exists=(r/'strong-closure.json').exists())))
'''.replace('LABEL',repr(p['label'])).replace('WANT',repr(want)).replace('CASES',repr(p['cases']))
result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code,text=True,capture_output=True,timeout=40)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
(H/('observation-'+stamp+'.json')).write_text(json.dumps(dict(actual_exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr,metadata_only=True),indent=2)+'\n')
print(result.stdout);print(result.stderr);raise SystemExit(result.returncode)
