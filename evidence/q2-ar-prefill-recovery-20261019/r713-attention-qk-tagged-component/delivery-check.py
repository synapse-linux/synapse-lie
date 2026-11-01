# SPDX-License-Identifier: MIT
"""Reconcile published CPU/GPU evidence without repeating the workload."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;P=E/'r712-attention-qk-tagged-preparation'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
v=read(H/'result.json');p=read(H/'window-plan.json');root=H/p['label']
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
for folder,report,validation in [
 (P,'ATTENTION-QK-TAGGED-PREPARATION-R712.md','qwen-attention-qk-tagged-preparation-r712-2026-11-01.json'),
 (H,'ATTENTION-QK-TAGGED-R713.md','qwen-attention-qk-tagged-component-r713-2026-11-01.json')]:
 published=read(folder/'publication-verification.json');assert published['passed']
 assert published['validation_sha256']==sha(R/'docs/development/validation'/validation)
 assert published['report_sha256']==sha(D/report)
assert read(H/'publication-verification.json')['result_sha256']==sha(H/'result.json')
for name in ['build-result.json','reader-verification.json']:
 for path,digest in read(H/name)['source_sha256'].items():assert sha(R/path)==digest,path
static=read(P/'static-audit.json');assert static['passed'] and len(static['native_functions_exact'])==7
assert read(P/'publication-verification.json')['static_audit_sha256']==sha(P/'static-audit.json')
for path,digest in static['source_sha256'].items():assert sha(R/path)==digest,path
machine=read(P/'machine-branch-proof.json');assert machine['passed'] and machine['negative_machine_controls']==48
for entry in static['resources'].values():assert entry['.private_segment_fixed_size']==0
review=read(root/'independent-review.json');replay=read(H/'remote-full-array-replay.json')
assert review['passed'] and replay['passed'] and replay['identical_to_frozen_review']
assert all(review.get(k)==value for k,value in replay['full_array_cpu_replay'].items())
assert len(replay['artifact_hashes_verified'])==36 and replay['artifact_hashes_reverified_after_replay']
assert sha(root/'plan.json')==sha(H/'window-plan.json')==v['receipt']['plan_sha256']
assert sha(root/'strong-closure.json')==v['receipt']['strong_sha256']
assert sha(root/'release.json')==v['receipt']['release_sha256']
external=read(H/'external-check.json');assert external['passed'] and len(external['scans'])==2
current=read(E/'CURRENT.json');assert current['latest_release']==v['receipt']
assert current['active_gpu_window'] is current['active_window'] is None
assert current['selected_normal_build']['binaries']['bench']['sha256']=='4254184f12603242e7eed57b681599d727806259672b72665e1c54f36aa30359'
old=json.loads(subprocess.check_output(['git','show','HEAD:evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'],cwd=R))
assert old['selected_normal_build']==current['selected_normal_build']
assert not v['default_enabled'] and not v['model_performance_measured'] and not v['model_caller_connected']
assert v['actual_GPU_launch_verified'] and v['complete_array_records']==23 and v['full_output_elements']==101117952
assert len(v['cells'])==8
for cell in v['cells']:
 assert len(cell['pairs'])==4 and set(cell['order_delta_percent'])=={'AB','BA'}
 if cell['mask']=='retained-actual-ordinal0':
  assert cell['latency_delta_percent']<0 and all(x<0 for x in cell['order_delta_percent'].values())
 assert cell['improving_pairs']==sum(x['delta_percent']<0 for x in cell['pairs'])
wide=next(c for c in v['cells']if c['context']==262144 and c['mask']=='identical')
assert wide['latency_delta_percent']>0
with (D/'ATTENTION-QK-TAGGED-R713-SAMPLES.csv').open(newline='') as stream:
 assert len(list(csv.DictReader(stream)))==96
for path in [R/'README.md',D/'README.md',D/'LATEST-EXPERIMENT-TESTS.md']:
 text=path.read_text();assert 'R713' in text and 'R702' in text
assert read(H/'closed-retention.json')['passed'] and read(P/'preparation-retention.json')['passed']
result=dict(passed=True,GPU_used=False,receipts_and_sources_reverified=True,
 original_model_benchmark_not_repeated=True,normal_selected='R654',new_model_PP_TG_claim=False,
 actual_GPU_operator_qualified=True,actual_workload_cells=8,measured_pairs_per_cell=4,
 complete_array_records=23,full_output_elements=101117952,artifact_hashes=36,
 four_actual_mask_means_and_both_orders_improve=True,identical256K_loss_retained=True,all_96_samples_retained=True,
 no_own_GPU_window_remaining=True,external_scans_precede_saved_CPU_replay=True,future_grant=False)
(H/'delivery-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
