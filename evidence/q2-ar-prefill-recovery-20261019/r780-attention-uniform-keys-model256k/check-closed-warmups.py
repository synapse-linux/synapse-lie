# SPDX-License-Identifier: MIT
"""Inspect both closed warmups; measured ABBA qualification remains pending."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
p = json.loads((H / 'window-plan.json').read_bytes())
want = hashlib.sha256((H / 'window-plan.json').read_bytes()).hexdigest()
code = '''import datetime,hashlib,importlib.util,json,os
from pathlib import Path
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
r=Path(ROOT);want=WANT;sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(r/'plan.json')==want
p=json.loads((r/'plan.json').read_bytes())
assert sha(r/'review.py')==p['staged_sha256']['review.py']
assert sha(r/'walk-review.py')==p['staged_sha256']['walk-review.py']
assert sha(r/'profile-review.py')==p['staged_sha256']['profile-review.py']
assert sha(r/'reference-frontiers.json')==p['staged_sha256']['reference-frontiers.json']
reference=json.loads((r/'reference-frontiers.json').read_bytes())['points']
assert[x['context']for x in reference]==list(range(2048,262145,2048))
spec=importlib.util.spec_from_file_location('frozen_closed_warmups',r/'review.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
reviews=[];hashes={}
for i in (2,3):
 stem=str(i)+'-'+p['case_specs'][i]['name'];path=r/(stem+'-case-review.json')
 ex=json.loads((r/(stem+'-exit.json')).read_bytes())
 assert ex['actual_exit_code']==ex['model_exit_code']==ex['independent_case_review_exit']==0
 assert not ex['model_timed_out']and ex['error']is None
 assert path.stat().st_size<8*1024*1024
 q=json.loads(path.read_bytes());m.command(r,i,p)
 assert q['candidate']is bool(i==3)and q['case']==p['case_specs'][i]['name']
 assert q['performance_assessed']is False and q['predeclared_process_warmup']is True
 assert q['policy']==m.storage_images(r,i,p)
 assert len(q['points'])==128
 for got,old in zip(q['points'],reference,strict=True):
  assert got['context']==old['context']
  assert got['native_output_ids']==old['native_output_ids']and len(got['native_output_ids'])==128
  assert all(type(got[key])is int and got[key]>0 for key in ('prefill_ns','decode_ns'))
 reviews.append(q);hashes[path.name]=sha(path)
assert[a['native_output_ids']for a in reviews[0]['points']]==[b['native_output_ids']for b in reviews[1]['points']]
print(json.dumps(dict(passed=True,observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 plan_sha256=want,closed_case_reviews_sha256=hashes,
 reference_sha256=sha(r/'reference-frontiers.json'),frozen_reviewer_sha256=sha(r/'review.py'),
 complete_original_model_walks=2,predeclared_process_warmups_only=True,frontiers_per_walk=128,full_output_streams=256,
 output_IDs_per_stream=128,all_output_streams_match_fixed_reference=True,
 command_geometry_and_selector_verified=True,whole_loaded_images_verified=True,
 source_storage_metadata_verified=True,CPU_only_inspection=True,new_GPU_work=False,
 model_throughput_assessed=False,full_ABBA_qualification_complete=False,quality_assessed=False)))
'''.replace('ROOT', repr('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + p['label'])).replace('WANT', repr(want))
compile(code, '<read-only-closed-pair>', 'exec')
child = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
    'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
    input=code.encode(), capture_output=True, timeout=40)
(H / 'closed-warmup-pair-proof.json').write_bytes(child.stdout)
(H / 'closed-warmup-pair-proof.stderr').write_bytes(child.stderr)
(H / 'closed-warmup-pair-proof-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode,
    read_only=True, new_GPU_work=False, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())) + '\n')
assert child.returncode == 0, child.stderr.decode(errors='replace')
result = json.loads(child.stdout)
assert result['passed'] and result['plan_sha256'] == want
print(json.dumps(result))
