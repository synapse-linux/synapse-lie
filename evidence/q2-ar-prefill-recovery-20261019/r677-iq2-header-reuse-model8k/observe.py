# SPDX-License-Identifier: MIT
"""Read only the exact current keeper's bounded receipts and progress."""
import datetime,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
p=json.loads((H/'window-plan.json').read_text());want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
assert want==(H/'window-plan.sha256').read_text().strip()
code='''from pathlib import Path
import hashlib,json,signal
signal.alarm(25)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==WANT
admission=json.loads((r/'admission.json').read_bytes())if(r/'admission.json').exists()else None
progress=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]if(r/'keeper-progress.jsonl').exists()else []
completed=[x for x in progress if x['event']=='case_complete']
index=len(completed);label=CASES[index]if index<len(CASES)else None
current=r/(str(index)+'-'+label+'.log')if label else None
tail=''
if current and current.exists():
 with current.open('rb')as f:
  size=f.seek(0,2);f.seek(max(0,size-8192));tail=f.read(8192).decode(errors='replace')
release=json.loads((r/'release.json').read_bytes())if(r/'release.json').exists()else None
print(json.dumps(dict(plan_sha256=WANT,admission=admission,progress=progress,
 current_case=label,current_log_tail=tail,release=release,
 release_sha256=hashlib.sha256((r/'release.json').read_bytes()).hexdigest()if release else None,
 strong_exists=(r/'strong-closure.json').exists(),kfd=[x.name for x in Path('/sys/class/kfd/kfd/proc').iterdir()])))
'''.replace('LABEL',repr(p['label'])).replace('WANT',repr(want)).replace('CASES',repr(p['cases']))
result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
 'paperboy@192.168.5.157','python3 -B -'],input=code,text=True,capture_output=True,timeout=40)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
(H/('observation-'+stamp+'.json')).write_text(json.dumps(dict(actual_exit_code=result.returncode,
 stdout=result.stdout,stderr=result.stderr,metadata_only=True),indent=2)+'\n')
if result.returncode==0:
 q=json.loads(result.stdout)
 print(json.dumps(dict(plan_sha256=q['plan_sha256'],admission=q['admission'],current_case=q['current_case'],completed=[v for v in q['progress']if v['event']=='case_complete'],last_progress=q['progress'][-1:]if q['progress']else [],release_sha256=q['release_sha256'],strong_exists=q['strong_exists'],kfd=q['kfd'])))
else:print(result.stdout);print(result.stderr)
raise SystemExit(result.returncode)
