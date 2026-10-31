# SPDX-License-Identifier: MIT
"""Read-only CPU comparison of completed diagnostic profiles,not throughput."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
remote=r'''from pathlib import Path
import hashlib,importlib.util,json,signal
signal.alarm(30)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q2-attention-wave-model256k-20261031-r641')
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(r/'plan.json');assert sha(r/'plan.json')=='31833237c25814466923be1769fcf8312034e4464a07e0f64d62bed46a311932'
assert sha(r/'profile-review.py')==p['staged_sha256']['profile-review.py']
s=importlib.util.spec_from_file_location('frozen_profile',r/'profile-review.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
profiles=[];inputs={}
for i in [0,1]:
 spec=p['case_specs'][i];stem=str(i)+'-'+spec['name'];ex=r/(stem+'-exit.json');proof=r/(stem+'-case-review.json')
 end=read(ex);assert end['actual_exit_code']==end['model_exit_code']==end['independent_case_review_exit']==0
 q=read(proof);assert q['candidate']is spec['candidate']and q['target_calls']==1152 and q['actual_prefill_chunks']==128
 assert q['policy']['actual_image_roles']==['parent','candidate']and q['policy']['private_OFF_module_residency_proven']
 profiles.append(q);inputs[proof.name]=sha(proof);inputs[ex.name]=sha(ex)
ledger=m.compare_profiles(*profiles)
assert ledger['closure_residual_ns']==0
print(json.dumps(dict(passed=True,read_only=True,GPU_used=False,new_model_requests=0,diagnostic_only=True,performance_assessed=False,plan_sha256=sha(r/'plan.json'),frozen_reader_sha256=sha(r/'profile-review.py'),input_sha256=inputs,actual_late_attention_calls=[x['target_calls']for x in profiles],actual_prefill_chunks=[x['actual_prefill_chunks']for x in profiles],target_ns=[x['target_ns']for x in profiles],prefill_totals=[x['prefill']for x in profiles],decode_counts_unchanged=profiles[0]['decode_counts']==profiles[1]['decode_counts'],ledger=ledger)))
'''
args=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result=subprocess.run(args,input=remote.encode(),capture_output=True,timeout=45)
(H/'profile-comparison.stdout.json').write_bytes(result.stdout);(H/'profile-comparison.stderr.log').write_bytes(result.stderr)
(H/'profile-comparison-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,read_only=True,GPU_used=False),indent=2)+'\n')
assert result.returncode==0,result.stderr.decode(errors='replace')
record=json.loads(result.stdout);assert record['passed']and record['ledger']['closure_residual_ns']==0
print(json.dumps({k:v for k,v in record.items()if k!='ledger'}))
