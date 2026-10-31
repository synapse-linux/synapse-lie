# SPDX-License-Identifier: MIT
"""Read-only consistency of selected artifacts, closure and the visible test index."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
c=read(H.parent/'CURRENT.json');x=read(H/'result.json');v=read(H/'verification.json')
p=read(H/'window-plan.json');d=read(H/'decision.json');r=H/p['label']
assert read(H/'publication-verification.json')['passed']and read(H/'finish-results.json')['passed']
assert read(H/'collection-thermal/result.json')['exit_code']==read(H/'replay-thermal/result.json')['exit_code']==read(H/'publication-thermal/result.json')['exit_code']==0
assert d['normal_selected_artifact_changed']and d['normal_delivery_GPU_verified']
assert d['minimum_gain_cutoff']is None and not d['posthoc_context_cutoff']
assert c['normal_delivery_pending']is None and c['normal_delivery']['status']=='DELIVERED'
assert c['r648']['actual_normal_GPU_launch_verified']and c['r648']['normal_artifact_selected']
assert c['r649']['result_sha256']==sha(H/'result.json')
assert c['r649']['aggregate']==x['aggregate']and c['r649']['points']==x['points']
assert c['owned_gpu_work_remaining']is False and c['runtime']is None
assert c['latest_release']['label']==p['label']and c['latest_release']['release_sha256']==v['release_sha256']
assert c['latest_release']['strong_sha256']==v['strong_sha256']
assert c['latest_canonical_C1_AR_points']==[dict(context=z['context'],PP_tps=z['candidate']['PP'],AR_tps=z['candidate']['AR'])for z in x['points']]
assert c['previous_selected_artifacts_R627']['binary_sha256']=='e68b3796afc2511be5ccd9a5c532fc96184e1b46a16d0643c66f9f54ef10bf30'
for field in ['binary','server_binary','captured_binary','qualification_captured_binary']:
 assert sha(c['selected_artifacts'][field])==c['selected_artifacts'][field+'_sha256'],field
for field in ['binary','server_binary','captured_binary']:
 assert sha(c['previous_selected_artifacts_R627'][field])==c['previous_selected_artifacts_R627'][field+'_sha256'],field
for name,want in read(r/'strong-closure.json')['artifact_hashes'].items():
 assert sha(R/p['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else r/name)==want,name
for file,want in p['source_sha256'].items():assert sha(R/file)==want,file
assert c['goal_achieved']is False and c['mtp'].startswith('Paused')
assert not d['fresh_normal_256K_curve']and not d['quality_assessed']and d['MTP_paused']
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
s=(D/'LATEST-EXPERIMENT-TESTS.md').read_text()
assert '**Latest actual test: R649 automatic normal delivery, complete and selected.**'in s
for n in ['HC-UP-PANEL-NORMAL8K-R649.md','HC-UP-PANEL-MODEL256K-R647.md','HC-UP-PANEL-MODEL8K-R646.md']:
 assert n in s and(D/n).exists()
out=dict(passed=True,CPU_only=True,new_GPU_work=False,selected_artifacts_verified=True,
 previous_R627_artifacts_preserved=True,all169artifact_hashes_reverified=True,
 exact_canonical_frontiers=True,test_index_links_and_status_verified=True,
 frozen_source_fingerprints_unchanged=True,closure_bound=True,MTP_paused=True,goal_complete=False)
(H/'handoff-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
