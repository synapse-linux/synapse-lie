# SPDX-License-Identifier: MIT
"""Read only closed profile reviews while the same warmup scope is running."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;p=json.loads((H/'window-plan.json').read_bytes());want=hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
code='''import hashlib,importlib.util,json
from pathlib import Path
r=Path(ROOT);want=WANT
assert hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()==want
p=json.loads((r/'plan.json').read_bytes());profiles=[];files={}
for i in (0,1):
 stem=str(i)+'-'+p['case_specs'][i]['name'];path=r/(stem+'-case-review.json')
 q=json.loads(path.read_bytes());ex=json.loads((r/(stem+'-exit.json')).read_bytes())
 assert ex['actual_exit_code']==ex['model_exit_code']==0 and ex['independent_case_review_exit']==0
 assert q['candidate']is bool(i)and q['depth']==262144 and q['actual_prefill_chunks']==128 and q['target_calls']==1524
 assert q['actual_complete_chunk_launch_verified']is bool(i)and q['policy']['loaded_images']['passed']
 assert sum(x['native_dense_calls']for x in q['chunks'])==12
 assert sum(x['native_early_calls']+x['specialized_early_calls']for x in q['chunks'])==372
 profiles.append(q);files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('closed_profiles',r/'profile-review.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ledger=m.compare_profiles(*profiles);assert ledger['closure_residual_ns']==0
assert profiles[0]['output_ids']==profiles[1]['output_ids']
print(json.dumps(dict(passed=True,plan_sha256=want,actual_original_model_launch=True,actual_selected_parent_calls=1524,actual_candidate_calls=1524,
 candidate_early_calls=372,candidate_late_calls=1152,native_dense_calls=12,all128_prefill_chunks_verified=True,
 actual_GPU_function_and_geometry_verified=True,whole_loaded_target_images_verified=True,other_prefill_and_decode_counts_geometry_exact=True,
 complete_profile_ledger_closes=True,profile_output_ID_matches=True,profile_case_reviews_sha256=files,
 model_throughput_measured=False,full_model_output_streams_complete=False,quality_assessed=False,new_GPU_work=False)))
'''.replace('ROOT',repr('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label'])).replace('WANT',repr(want))
q=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code.encode(),capture_output=True,timeout=40)
(H/'actual-model-launch-proof.json').write_bytes(q.stdout);(H/'actual-model-launch-proof.stderr').write_bytes(q.stderr);(H/'actual-model-launch-proof-exit.json').write_text(json.dumps(dict(actual_exit_code=q.returncode,read_only=True))+'\n');assert q.returncode==0,q.stderr.decode(errors='replace');print(q.stdout.decode())
