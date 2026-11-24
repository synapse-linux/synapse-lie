# SPDX-License-Identifier: MIT
"""Verify the visible result, exact current closure and unchanged selected model."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
c=read(H.parent/'CURRENT.json');x=read(H/'result.json');p=read(H/'window-plan.json')
assert read(H/'publication-verification.json')['passed']
assert read(H/'publication-verification-thermal/result.json')['exit_code']==0
assert c['r651']['status']=='COMPLETE_RELEASED_REPLAYED_COMPONENT_POSITIVE_MODEL_PENDING'
assert c['r651']['result_sha256']==sha(H/'result.json')
assert c['latest_release']['label']==p['label']and c['latest_release']['release_sha256']==x['release_sha256']
assert c['latest_release']['strong_sha256']==x['strong_sha256']
assert c['owned_gpu_work_remaining']is False and c['runtime']is None
assert c['r651']['normal_default_changed']is False and c['r651']['model_inference']is False
assert c['goal_achieved']is False and c['mtp'].startswith('Paused')
assert c['selected_artifacts']['binary_sha256']=='72acd8d6267d699579eab0dbe3503d6ce377375ff1f5b2a5ef6cd98f332c5cf2'
for k in ['binary','server_binary','captured_binary','qualification_captured_binary']:
 assert sha(c['selected_artifacts'][k])==c['selected_artifacts'][k+'_sha256']
receipt=R/c['r651']['receipt'];assert sha(receipt)==c['r651']['receipt_sha256']
prov=read(R/'third_party/gufo/qwen-ssm-grid4-fixed-qualification.json')
assert prov['actual_GPU_followup']==str(receipt.relative_to(R))and prov['GPU_numerical_qualified']
assert prov['model_performance_assessed']is False and prov['reference_functions']['normal_model_selects_candidate']is False
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
text=(D/'LATEST-EXPERIMENT-TESTS.md').read_text()
assert '**Latest completed GPU test: R651 current SSM fixed-grid operator.**'in text
assert '**Latest original-model benchmark: R649 automatic normal delivery, complete and selected.**'in text
for n in ['SSM-GRID4-FIXED-COMPONENT-R651.md','SSM-GRID4-FIXED-COMPONENT-R651-SAMPLES.csv','HC-UP-PANEL-NORMAL8K-R649.md']:
 assert n in text and(D/n).exists()
out=dict(passed=True,CPU_only=True,new_GPU_work=False,actual_result_and_closure_consistent=True,
 current_index_distinguishes_operator_and_model_evidence=True,selected_R648_artifacts_unchanged=True,
 model_integration_and_model_rate_gates_open=True,MTP_paused=True,future_grant=False,goal_complete=False)
(H/'handoff-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
