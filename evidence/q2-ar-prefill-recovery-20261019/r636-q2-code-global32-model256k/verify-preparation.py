# SPDX-License-Identifier: MIT
"""Verify an admitted preparation without claiming the live benchmark complete."""
import hashlib,json,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');c=read(H/'preparation-verification.json');m=read(H/'method-checks.json');f=read(H/'freeze-controls.json');a=read(H/'admission-observation.json')
assert c['passed']and c['preparation_only']and not c['GPU_scope_complete']and not c['performance_comparison_complete']
assert c['plan_sha256']==sha(H/'window-plan.json')==a['admission']['plan_sha256']
assert a['supervisor_identity_matches'] and a['admission']['preflight_exits']=={'qwen-control':0,'qwen-candidate':0}
assert m['passed']and m['actual_closed_full256K_walk_and_native_trace_replayed']and m['full_frontiers']==128 and m['native_Q2_calls']==6144
assert len(m['negative_controls'])==49 and len(m['stage_negative_controls'])==6 and f['passed'] and len(f['negative_controls'])==19
for n,w in p['source_sha256'].items():assert sha(R/n)==w,n
for n,w in p['analysis_source_sha256'].items():assert sha(R/n)==w,n
for n,local in p['local_inputs'].items():assert sha(R/local)==p['staged_sha256'][n]and(R/local).stat().st_size==p['staged_sizes'][n],n
assert p['depths']==list(range(2048,262145,2048))and p['expected_rows_by_point']==[2048]*128
assert p['expected_q2_dispatch_counts']=={'Q2_down_per_chunk':48,'chunks_per_profile':128,'Q2_down_per_profile':6144}
assert p['expected_event_counts']['job']==p['expected_event_counts']['walk_point']==128
assert len(p['case_specs'])==8 and sum(x['measured']for x in p['case_specs'])==4
assert p['same_binary']and p['same_executable_path']and not p['binary_or_kernel_rebuilt']
assert not p['normal_default_changed']and p['leases']==[]and p['ports']==[]
receipt=R/'docs/development/validation/qwen-q2-code-global32-model256k-r636-preparation-2026-10-30.json';assert read(receipt)==c
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
for dest in re.findall(r'\]\(([^)]+)\)',(D/'Q2-CODE-GLOBAL32-MODEL256K-R636-PLAN.md').read_text()):assert(D/dest).exists(),dest
current=read(H.parent/'CURRENT.json');assert current['r636']['plan_sha256']==c['plan_sha256'] and current['r636']['GPU_scope_complete']is False
assert current['active_runtime']['label']==p['label'] and current['selected_build']=='build/q2-ssm-lds-layout-normal-r627'
out=dict(passed=True,preparation_only=True,benchmark_complete=False,all_frozen_inputs_rehashed=True,source_and_binary_unchanged=True,full_CPU_reader_controls_pass=True)
(H/'preparation-check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
