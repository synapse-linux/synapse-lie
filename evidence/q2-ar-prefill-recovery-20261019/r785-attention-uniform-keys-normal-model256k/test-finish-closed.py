# SPDX-License-Identifier: MIT
"""Exercise retained-pair reuse and check-plan without any SSH or inference."""
import copy,hashlib,importlib.util,json,os,subprocess,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
s=importlib.util.spec_from_file_location('finish',H/'finish-closed.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
want='a'*64;reject=[]
with tempfile.TemporaryDirectory()as tmp:
 r=Path(tmp);p=r/'pair.json';assert m.verified_retained_pair(p,r,want)is False
 hashes={}
 for n in ['4-control-a-case-review.json','5-candidate-a-case-review.json']:
  (r/n).write_text('{}\n');hashes[n]=hashlib.sha256((r/n).read_bytes()).hexdigest()
 (r/'strong-closure.json').write_text(json.dumps(dict(artifact_hashes=hashes)))
 proof=dict(passed=True,plan_sha256=want,complete_original_model_walks=2,frontiers_per_walk=128,full_output_streams=256,output_IDs_per_stream=128,all_output_streams_match_fixed_reference=True,new_GPU_work=False,model_throughput_assessed=False,closed_case_reviews_sha256=hashes)
 p.write_text(json.dumps(proof));assert m.verified_retained_pair(p,r,want)is True
 for k,v in [('passed',False),('plan_sha256','b'*64),('complete_original_model_walks',1),('frontiers_per_walk',127),('full_output_streams',255),('output_IDs_per_stream',127),('all_output_streams_match_fixed_reference',False),('new_GPU_work',True),('model_throughput_assessed',True),('closed_case_reviews_sha256',{})]:
  q=copy.deepcopy(proof);q[k]=v;p.write_text(json.dumps(q))
  try:m.verified_retained_pair(p,r,want)
  except AssertionError:reject.append(k)
  else:raise AssertionError('Bad retained pair accepted: '+k)
 p.write_text(json.dumps(proof));(r/'4-control-a-case-review.json').write_text('{"changed":true}\n')
 try:m.verified_retained_pair(p,r,want)
 except AssertionError:reject.append('changed-collected-review')
 else:raise AssertionError('Changed collected review accepted')
assert not(H/'finish-closed-start.json').exists()
q=subprocess.run([sys.executable,'-B',str(H/'finish-closed.py'),'--check-plan'],capture_output=True,text=True,timeout=10)
assert q.returncode==0,q.stderr;result=json.loads(q.stdout);assert result['passed']and result['plan_only']and not result['GPU_used']
assert not(H/'finish-closed-start.json').exists()and not(H/'verification.json').exists()
(H/'finish-preparation-tests.json').write_text(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,SSH_started=False,active_model_outputs_read=False,retained_pair_defects_refused=reject,actual_check_plan_exit=q.returncode,source_sha256=hashlib.sha256((H/'finish-closed.py').read_bytes()).hexdigest()),indent=2)+'\n')
print(json.dumps(dict(passed=True,negative_controls=len(reject),SSH_started=False,GPU_used=False)))
