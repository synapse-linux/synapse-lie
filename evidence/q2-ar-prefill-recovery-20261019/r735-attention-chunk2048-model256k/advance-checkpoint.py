# SPDX-License-Identifier: MIT
"""Advance only a verified live checkpoint; leave final benchmark unproven."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
p=json.loads((H/'window-plan.json').read_bytes());o=json.loads((H/'live-2.stdout.json').read_bytes());assert o['supervisor_live_exact']and o['all_KFD_clients_owned']and o['KFD']and not o['release_present']
assert len(o['command_exits'])==1 and o['command_exits'][0]['exit']['actual_exit_code']==0
c=json.loads((E/'CURRENT.json').read_bytes());s=c['active_gpu_window'];assert s['plan_sha256']==o['plan_sha256']
s.update(observed_at=o['observed_at'],observation_sha256=hashlib.sha256((H/'live-2.stdout.json').read_bytes()).hexdigest(),current_case=p['case_specs'][len(o['command_exits'])]['name'],completed_commands=len(o['command_exits']),completed_case_reviews_passed=True)
c['active_window']=s;c['active_runtime']['observed_at']=o['observed_at'];(E/'CURRENT.json').write_text(json.dumps(c,indent=2)+'\n')
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-CHUNK2048-MODEL256K-R735-PLAN.md'
with D.open('a')as out:out.write(f"\nLater observation `{o['observed_at']}` verifies the same supervisor and its\nowned GPU client alive. The control256K profile and its independent case\nreview exit0;the candidate profile is active. Completed commands1/8. No\nmeasured ABBA walk or new PP/TG result is complete at this checkpoint.\n")
prov=R/'third_party/gufo/qwen-attention-chunk2048.json';r=json.loads(prov.read_bytes());r.update(model_caller_built_and_linked=True,model_caller_GPU_execution_verified=False,model_performance=False,default_enabled=False,
 caller='Existing R718 executor -> shared C17 ordinary-prefill request/view owner -> private same-binary OFF/ON submit. Exact numerical object imported; no executor recompile.',
 model_preparation='docs/development/validation/qwen-attention-chunk2048-model-preparation-r733-2026-11-05.json',model_scope='R735 full128frontier original-Q2 scope active;final numerical/launch/performance verdict pending')
for n in ['tools/qualification/attention-chunk2048-model.h','tools/qualification/attention-chunk2048-model-submit.c','tools/qualification/attention-chunk2048-model-residency.hip']:r['source_sha256'][n]=hashlib.sha256((R/n).read_bytes()).hexdigest()
prov.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(passed=True,completed_commands=1,model_benchmark_complete=False)))
