# SPDX-License-Identifier: MIT
"""Read only terminal warmup proofs; timings are deliberately not published."""
import datetime,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
p=json.loads((H/'window-plan.json').read_bytes());want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
code='''import hashlib,json,signal
from pathlib import Path
signal.alarm(25)
p=PLAN;want=WANT
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==want
events=[json.loads(x) for x in (r/'keeper-progress.jsonl').read_text().splitlines()]
completed={x['index']:x for x in events if x['event']=='case_complete'}
refpath=r/'reference-frontiers.json'
assert hashlib.sha256(refpath.read_bytes()).hexdigest()==p['staged_sha256'][refpath.name]
reference=[x['native_output_ids'] for x in json.loads(refpath.read_bytes())['points']]
records=[]
for i in [2,3]:
 if i not in completed:continue
 spec=p['case_specs'][i];assert spec['warmup'] and not spec['measured']
 assert completed[i]['actual_exit_code']==0
 stem=str(i)+'-'+spec['name'];end=json.loads((r/(stem+'-exit.json')).read_bytes())
 assert end['actual_exit_code']==end['model_exit_code']==end['independent_case_review_exit']==0
 path=r/(stem+'-case-review.json');proof=json.loads(path.read_bytes());points=proof['points']
 assert [x['context'] for x in points]==list(range(2048,262145,2048))
 outputs=[x['native_output_ids'] for x in points]
 assert outputs==reference and all(len(x)==128 for x in outputs)
 records.append(dict(case=spec['name'],candidate=spec['candidate'],actual_exit_code=0,
  points=128,last_context=262144,full_output_streams_verified=128,
  case_review_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
  output_streams_sha256=hashlib.sha256(json.dumps(outputs,separators=(',',':')).encode()).hexdigest(),
  measured=False,performance_result_claimed=False))
print(json.dumps(dict(passed=True,plan_sha256=want,GPU_used=False,new_model_requests=0,
 terminal_warmups=records,final_strong_inventory_crosscheck_pending=True,full_ABBA_pending=True)))
'''.replace('PLAN',repr(p)).replace('WANT',repr(want))
r=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
    'paperboy@192.168.5.157','ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
    input=code.encode(),capture_output=True,timeout=40)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
wrapper=dict(actual_exit_code=r.returncode,stdout=r.stdout.decode(errors='replace'),stderr=r.stderr.decode(errors='replace'),metadata_only=True)
(H/('warmup-gates-observation-'+stamp+'.json')).write_text(json.dumps(wrapper,indent=2)+'\n')
assert r.returncode==0,wrapper
q=json.loads(r.stdout);assert q['passed'] and q['plan_sha256']==want
(H/'warmup-gates-latest.json').write_bytes(r.stdout);print(r.stdout.decode())
