# SPDX-License-Identifier: MIT
"""Read bounded live metadata from the existing R559; never launch inference."""
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
raw = (H / 'window-plan.json').read_bytes()
want = hashlib.sha256(raw).hexdigest()
assert want == (H / 'window-plan.sha256').read_text().strip()
p = json.loads(raw)
code = '''from pathlib import Path
import hashlib,json,signal
signal.alarm(25)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==WANT
p=json.loads((r/'plan.json').read_text());a=json.loads((r/'admission.json').read_text())
progress=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]
done=[x for x in progress if x['event']=='case_complete'];i=len(done)
spec=p['case_specs'][i]if i<len(p['case_specs'])else None
point=None;size=None
if spec:
 f=r/(str(i)+'-'+spec['name']+'.jsonl')
 if f.exists():
  with f.open('rb')as stream:
   size=stream.seek(0,2);stream.seek(max(0,size-2*1024*1024));tail=stream.read(2*1024*1024)
  for line in tail.splitlines():
   if b'"event"'in line[:80]and b'"walk_point"'in line[:80]:
    try:q=json.loads(line)
    except json.JSONDecodeError:continue
    if q.get('event')=='walk_point':point=dict(point=q['point'],physical_context=q['prompt_tokens'],new_prefill_tokens=q['prefill_tokens'],output_tokens=q['output_tokens'])
proc=Path('/proc')/str(a['supervisor_pid']);live=False
if(proc/'stat').exists():live=int((proc/'stat').read_text().rsplit(') ',1)[1].split()[19])==a['supervisor_start_ticks']
release=(r/'release.json').exists()
print(json.dumps(dict(plan_sha256=WANT,supervisor_identity_live=live,completed_cases=len(done),current_case=spec['name']if spec else None,current_is_warmup=spec['warmup']if spec else None,current_is_measured=spec['measured']if spec else None,latest_completed_frontier=point,jsonl_bytes=size,release_exists=release,actual_kfd_clients=[x.name for x in Path('/sys/class/kfd/kfd/proc').iterdir()],observer_started_GPU_work=False,read_only_metadata=True,final_review_pending=not release)))
'''.replace('LABEL', repr(p['label'])).replace('WANT', repr(want))
result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'nice -n 10 python3 -B -'],
    input=code, text=True, capture_output=True, timeout=40)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
(H / ('frontier-observation-' + stamp + '.json')).write_text(json.dumps(dict(
    actual_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr, metadata_only=True), indent=2) + '\n')
print(result.stdout)
print(result.stderr)
raise SystemExit(result.returncode)
