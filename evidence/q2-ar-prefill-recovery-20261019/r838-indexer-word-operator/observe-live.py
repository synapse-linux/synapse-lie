# SPDX-License-Identifier: MIT
"""One read-only observation of this exact keeper identity; never starts work."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
plan=json.loads((H/'window-plan.json').read_bytes())
want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
source=r'''import datetime,hashlib,json
from pathlib import Path
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
assert hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()==WANT
a=json.loads((root/'admission.json').read_bytes());assert a['plan_sha256']==WANT
proc=Path('/proc',str(a['supervisor_pid']),'stat');live=False
if proc.exists():
 fields=proc.read_text().rsplit(') ',1)[1].split()
 live=fields[0]not in('Z','X')and int(fields[19])==a['supervisor_start_ticks']
rows=[json.loads(v)for v in (root/'numerical/fixture.jsonl').read_text().splitlines()]
out=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),keeper_live=live,
 admission=a,fixture_exit=json.loads((root/'numerical/fixture-exit.json').read_bytes()),
 fixture_records=len(rows),fixture_complete=rows[-1],archive_compressed_bytes=(root/'numerical/arrays.bin.gz').stat().st_size,
 review_present=(root/'independent-review.json').exists(),released=(root/'release.json').exists(),
 KFD=[p.name for p in Path('/sys/class/kfd/kfd/proc').iterdir()])
if out['review_present']:out['review_passed']=json.loads((root/'independent-review.json').read_bytes())['passed']
print(json.dumps(out))
'''.replace('LABEL',repr(plan['label'])).replace('WANT',repr(want))
child=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
    '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],
    input=source.encode(),capture_output=True,timeout=45)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
record=dict(actual_exit_code=child.returncode,stdout=child.stdout.decode(errors='replace'),
    stderr=child.stderr.decode(errors='replace'),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    plan_sha256=want,remote_read_only=True,new_GPU_work=False)
with(H/('status-'+stamp+'.json')).open('x')as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(record))
raise SystemExit(child.returncode)
