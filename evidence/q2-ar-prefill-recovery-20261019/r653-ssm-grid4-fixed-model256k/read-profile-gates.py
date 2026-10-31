# SPDX-License-Identifier: MIT
"""Read completed R653 diagnostics only; no new workload or rate claim."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
p=json.loads((H/'window-plan.json').read_bytes());want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
code='''import hashlib,json,signal
from pathlib import Path
signal.alarm(25)
p=PLAN;want=WANT
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==want
read=lambda n:json.loads((r/n).read_bytes())
rows=[]
for i in [0,1]:
 stem=str(i)+'-'+p['case_specs'][i]['name'];name=stem+'-case-review.json'
 end=read(stem+'-exit.json');q=read(name)
 assert end['actual_exit_code']==end['model_exit_code']==end['independent_case_review_exit']==0
 assert q['candidate'] is bool(i) and q['depth']==262144 and q['actual_prefill_chunks']==128
 assert q['target_calls']==4608 and q['actual_grid4_fixed_calls']==(4608 if i else 0)
 assert q['HC_preparation_calls']==96 and q['policy']['HC_preparation']['mirror_bytes']==629145600
 assert q['policy']['actual_image_roles']==['parent','candidate']
 assert q['policy']['loaded_images']['passed']
 rows.append(dict(case=p['cases'][i],case_review_sha256=hashlib.sha256((r/name).read_bytes()).hexdigest(),
  actual_exit_code=0,candidate=bool(i),chunks=128,SSM_target_calls=4608,
  grid4_fixed_calls=q['actual_grid4_fixed_calls'],HC_packs=96,complete_loaded_images_passed=True))
print(json.dumps(dict(passed=True,plan_sha256=want,GPU_used=False,new_model_requests=0,
 diagnostics=rows,final_strong_inventory_crosscheck_pending=True,unprofiled_full_curve_pending=True)))
'''.replace('PLAN',repr(p)).replace('WANT',repr(want))
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
      'paperboy@192.168.5.157','ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
q=subprocess.run(argv,input=code.encode(),capture_output=True,timeout=40)
(H/'profile-gates-exit.json').write_text(json.dumps(dict(actual_exit_code=q.returncode,reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),stderr=q.stderr.decode(errors='replace')),indent=2)+'\n')
assert q.returncode==0,q.stderr.decode(errors='replace')
data=json.loads(q.stdout);assert data['passed'] and data['plan_sha256']==want
(H/'profile-gates.json').write_bytes(q.stdout);print(q.stdout.decode())
