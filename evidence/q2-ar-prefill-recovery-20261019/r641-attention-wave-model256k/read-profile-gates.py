# SPDX-License-Identifier: MIT
"""Observe completed diagnostic gates without altering the active workload."""
import json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
code=r'''import hashlib,importlib.util,json,os,signal
from pathlib import Path
signal.alarm(25)
os.environ.update(ROCR_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q2-attention-wave-model256k-20261031-r641')
p=json.loads((r/'plan.json').read_text());source=r/'profile-review.py'
assert hashlib.sha256(source.read_bytes()).hexdigest()==p['staged_sha256']['profile-review.py']
spec=importlib.util.spec_from_file_location('frozen_profile_gate',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
profiles=[json.loads((r/(str(i)+'-'+s['name']+'-case-review.json')).read_text())for i,s in enumerate(p['case_specs'][:2])]
ledger=m.compare_profiles(*profiles)
summary=[]
for d in profiles:
 assert d['target_calls']==1152 and d['actual_prefill_chunks']==128
 assert d['policy']['private_OFF_module_residency_proven']
 summary.append(dict(case=d['case'],candidate=d['candidate'],actual_prefill_chunks=128,
  late_attention_calls=1152,first_candidate_frontier=d['first_candidate_frontier'],
  actual_wave_staging_launch_verified=d['actual_wave_staging_launch_verified'],
  native_dense_calls=sum(x['native_dense_calls']for x in d['chunks']),
  native_early_calls=sum(x['native_early_calls']for x in d['chunks']),
  native_late_calls=sum(x['native_late_calls']for x in d['chunks']),
  wave_staging_calls=sum(x['wave_staging_calls']for x in d['chunks']),
  whole_images_verified_in_this_arm=d['policy']['actual_image_roles'],
  trace_sha256=d['sha256'],diagnostic_late_attention_ns=d['target_ns']))
print(json.dumps(dict(passed=True,read_only_interim_observation=True,profiles=summary,
 all_other_dispatch_and_geometry_and_AR_counts_equal=True,
 profile_interval_closure_residual_ns=ledger['closure_residual_ns'],
 model_throughput_assessed=False,final_frozen_review_still_required=True)))
'''
result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
 '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code,
 text=True,capture_output=True,timeout=40)
record=dict(actual_exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
if result.returncode==0:record['observed']=json.loads(result.stdout)
with(H/'profile-gates-observation.json').open('x')as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(record['observed']if result.returncode==0 else record),flush=True)
raise SystemExit(result.returncode)
