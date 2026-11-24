# SPDX-License-Identifier: MIT
"""Observe completed frozen profile gates during the unmeasured warmup only."""
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
code = r'''import hashlib,importlib.util,json,signal
from pathlib import Path
signal.alarm(25)
r=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-hc-up-panel-model256k-20261031-r647')
p=json.loads((r/'plan.json').read_bytes())
events=[json.loads(x)for x in(r/'keeper-progress.jsonl').read_text().splitlines()]
done=[x['index']for x in events if x['event']=='case_complete']
assert done in ([0,1],[0,1,2]),'Observe only while unmeasured warmup is active'
source=r/'profile-review.py'
assert hashlib.sha256(source.read_bytes()).hexdigest()==p['staged_sha256']['profile-review.py']
s=importlib.util.spec_from_file_location('frozen_profile',source);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
profiles=[];inputs={}
for i,spec in enumerate(p['case_specs'][:2]):
 stem=str(i)+'-'+spec['name'];exit=json.loads((r/(stem+'-exit.json')).read_bytes())
 assert exit['actual_exit_code']==exit['model_exit_code']==exit['independent_case_review_exit']==0
 assert exit['error']is None and exit['model_timed_out']is False
 f=r/(stem+'-case-review.json');raw=f.read_bytes();inputs[f.name]=hashlib.sha256(raw).hexdigest()
 q=json.loads(raw);assert q['actual_prefill_chunks']==128 and q['target_calls']==12032 and q['preparation_calls']==96
 assert q['actual_HC_panel_launch_verified']is spec['candidate']
 assert q['policy']['actual_image_roles']==['parent','candidate','carry']
 assert q['policy']['private_OFF_module_residency_proven']
 assert q['policy']['hc_preparation']['actual_source_inventory']==p['expected_hc_inventory']
 profiles.append(q)
ledger=m.compare_profiles(*profiles)
assert ledger['closure_residual_ns']==0
summary=[dict(case=q['case'],candidate=q['candidate'],target_calls=q['target_calls'],packs=q['preparation_calls'],chunks=q['actual_prefill_chunks'],HC_ns=q['target_ns'],prefill=q['prefill'],GPU_pack_ns=q['GPU_pack_ns'],trace_sha256=q['sha256'],all_three_loaded_images_exact=True)for q in profiles]
print(json.dumps(dict(passed=True,read_only_interim_observation=True,profiles=summary,input_sha256=inputs,
 ledger=ledger,model_throughput_assessed=False,final_frozen_review_and_inventory_still_required=True)))
'''
run = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                      '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
                     input=code, text=True, capture_output=True, timeout=40)
record = dict(actual_exit_code=run.returncode, stdout=run.stdout, stderr=run.stderr)
if run.returncode == 0:
    record['observed'] = json.loads(run.stdout)
with (H / 'profile-gates-observation.json').open('x') as stream:
    stream.write(json.dumps(record, indent=2) + '\n')
print(json.dumps(record['observed'] if run.returncode == 0 else record))
raise SystemExit(run.returncode)
