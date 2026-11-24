# SPDX-License-Identifier: MIT
"""Read only this keeper's bounded metadata and last fixture events."""
import datetime,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;p=json.loads((H/'window-plan.json').read_text());want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
assert want==(H/'window-plan.sha256').read_text().strip()
code="""import hashlib,json,signal
from pathlib import Path
signal.alarm(25)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==WANT
read=lambda n:json.loads((r/n).read_text())if(r/n).is_file()else None
log=r/'fixture.jsonl';records=[]
if log.is_file():
 assert log.stat().st_size<=1048576
 for line in log.read_text().splitlines():
  try:records.append(json.loads(line))
  except ValueError:pass
errors=(r/'fixture.stderr').read_text()[-4096:]if(r/'fixture.stderr').is_file()else''
print(json.dumps(dict(plan_sha256=WANT,admission=read('admission.json'),release=read('release.json'),strong_exists=(r/'strong-closure.json').is_file(),numeric_records=sum(bool(x.get('numerics'))for x in records),timing_records=sum(bool(x.get('timing'))for x in records),last_events=records[-4:],fixture_errors=errors,kfd=[x.name for x in Path('/sys/class/kfd/kfd/proc').iterdir()])))
""".replace('LABEL',repr(p['label'])).replace('WANT',repr(want))
r=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code,text=True,capture_output=True,timeout=40)
name='observation-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json'
(H/name).write_text(json.dumps(dict(actual_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,metadata_only=True),indent=2)+'\n');print(r.stdout);print(r.stderr);raise SystemExit(r.returncode)
