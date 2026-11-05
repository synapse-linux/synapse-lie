# SPDX-License-Identifier: MIT
"""Read scalar timings only from immutable completed cases of the active run."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
PLAN_SHA = 'bc04640a16b5dfe2f459dcd6041f6a5cbcf7b470197e78be0870f6e977e1acd2'
raw = (H / 'window-plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest() == PLAN_SHA
p = json.loads(raw)
remote = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + p['label']
source = r'''import hashlib,json
from pathlib import Path
r=Path(REMOTE)
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==PLAN_SHA
plan=json.loads((r/'plan.json').read_bytes())
events=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]
walks=[]
for event in events:
 if event.get('event')!='case_complete' or event['index']<4:continue
 assert event['actual_exit_code']==0
 index=event['index'];name=event['case'];assert plan['cases'][index]==name
 stem=str(index)+'-'+name
 exit_raw=(r/(stem+'-exit.json')).read_bytes();ex=json.loads(exit_raw)
 assert ex['actual_exit_code']==ex['model_exit_code']==ex['independent_case_review_exit']==0
 raw=(r/(stem+'-case-review.json')).read_bytes();q=json.loads(raw)
 assert q['performance_assessed'] and not q['predeclared_process_warmup']
 points=q['points'];assert [x['context']for x in points]==list(range(2048,262145,2048))
 assert all(type(x[k])is int and x[k]>0 for x in points for k in ('prefill_ns','decode_ns'))
 assert all(len(x['native_output_ids'])==128 for x in points)
 def rates(pp_ns,tg_ns,n=1):
  return dict(PP_tps=n*2048e9/pp_ns,AR_tps=n*128e9/tg_ns)
 selected=[dict(context=x['context'],prefill_ns=x['prefill_ns'],decode_ns=x['decode_ns'],
  **rates(x['prefill_ns'],x['decode_ns']))for x in points if x['context']in(2048,8192,32768,131072,262144)]
 pp=sum(x['prefill_ns']for x in points);tg=sum(x['decode_ns']for x in points)
 walks.append(dict(case=name,case_index=index,source_review_sha256=hashlib.sha256(raw).hexdigest(),
  source_exit_sha256=hashlib.sha256(exit_raw).hexdigest(),validated_frontiers=128,
  aggregate=dict(prefill_ns=pp,decode_ns=tg,**rates(pp,tg,128)),selected_contexts=selected))
print(json.dumps(dict(walks=walks,completed_measured_walks=len(walks),read_only=True,
 workload_started_or_restarted=False,comparison_complete=len(walks)==4)))
'''.replace('REMOTE', repr(remote)).replace('PLAN_SHA', repr(PLAN_SHA))
compile(source, 'completed-walk-scalar-reader', 'exec')
result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
    input=source, text=True, capture_output=True, timeout=45)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out = dict(schema='lie.active-normal-q8.completed-walk-scalars.v1', observed_at=stamp,
           actual_exit_code=result.returncode, stderr=result.stderr, stdout=result.stdout,
           plan_sha256=PLAN_SHA, provisional_until_final_review=True,
           artifact_promoted=False, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
if result.returncode == 0:
    out['observed'] = json.loads(result.stdout)
with (H / ('completed-walks-' + stamp + '.json')).open('x') as f:
    json.dump(out, f, indent=2)
    f.write('\n')
print(json.dumps(out))
raise SystemExit(result.returncode)
