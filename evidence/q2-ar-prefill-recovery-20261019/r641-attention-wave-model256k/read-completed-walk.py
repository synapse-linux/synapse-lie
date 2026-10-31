# SPDX-License-Identifier: MIT
"""Read one closed measured walk; never treat it as a complete ABBA verdict."""
import json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent
index=int(sys.argv[1]);assert index in (4,5,6,7)
code=r'''import hashlib,json,signal
from pathlib import Path
signal.alarm(25)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q2-attention-wave-model256k-20261031-r641')
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=read(r/'plan.json');assert sha(r/'plan.json')=='31833237c25814466923be1769fcf8312034e4464a07e0f64d62bed46a311932'
index=INDEX;s=p['case_specs'][index];stem=str(index)+'-'+s['name'];q=read(r/(stem+'-case-review.json'));ex=read(r/(stem+'-exit.json'))
assert s['measured']and not s['warmup']and not s['profiled']
assert ex['actual_exit_code']==ex['model_exit_code']==ex['independent_case_review_exit']==0
assert q['performance_assessed']and not q['predeclared_process_warmup']and q['candidate']is s['candidate']
assert len(q['points'])==128 and [x['context']for x in q['points']]==p['depths']
rows=[]
for x in q['points']:
 a,b=x['prefill_ns'],x['decode_ns'];assert type(a)is type(b)is int and a>0 and b>0
 rows.append(dict(context=x['context'],prefill_ns=a,decode_ns=b,PP=2048e9/a,AR=128e9/b))
print(json.dumps(dict(passed=True,read_only=True,single_measured_walk_only=True,complete_ABBA=False,
 final_strong_inventory_crosscheck_pending=True,case=s['name'],candidate=s['candidate'],
 input_sha256={stem+'-case-review.json':sha(r/(stem+'-case-review.json')),stem+'-exit.json':sha(r/(stem+'-exit.json'))},
 points=rows,new_model_requests=0,new_GPU_work=False)))
'''.replace('INDEX',str(index))
result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
 '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code,
 text=True,capture_output=True,timeout=40)
record=dict(actual_exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
if result.returncode==0:record['observed']=json.loads(result.stdout)
with(H/(f'measured-walk-{index}-observation.json')).open('x')as f:json.dump(record,f,indent=2);f.write('\n')
if result.returncode:
 print(json.dumps(record));raise SystemExit(result.returncode)
d=record['observed'];depths=(2048,8192,16384,32768,65536,131072,262144)
print(json.dumps(dict(passed=True,case=d['case'],complete_ABBA=False,
 points=[x for x in d['points']if x['context']in depths])))
