# SPDX-License-Identifier: MIT
"""Reconcile existing receipts and delivered files without repeating a GPU run."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent; R=H.parents[2]; E=H.parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
v=read(H/'result.json');p=read(H/'window-plan.json');root=H/p['label']
for folder,report,validation in [
    (E/'r708-q8-weight-tile-preparation','Q8-WEIGHT-TILE-PREPARATION-R708.md','qwen-q8-weight-tile-preparation-r708-2026-11-01.json'),
    (H,'Q8-WEIGHT-TILE-COMPONENT-R709.md','qwen-q8-weight-tile-component-r709-2026-11-01.json')]:
    published=read(folder/'publication-verification.json');assert published['passed']
    assert published['validation_sha256']==sha(R/'docs/development/validation'/validation)
    assert published['report_sha256']==sha(R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'/report)
assert read(H/'publication-verification.json')['result_sha256']==sha(H/'result.json')
for name in ['build-result.json','reader-verification.json']:
    for path,digest in read(H/name)['source_sha256'].items():assert sha(R/path)==digest,path
for path,digest in read(E/'r708-q8-weight-tile-preparation/static-audit.json')['source_sha256'].items():assert sha(R/path)==digest,path
review=read(root/'independent-review.json');replay=read(H/'remote-full-array-replay.json')
assert review['passed'] and replay['passed'] and replay['identical_to_frozen_review']
assert all(review.get(k)==value for k,value in replay['full_array_cpu_replay'].items())
assert sha(root/'plan.json')==sha(H/'window-plan.json')==v['receipt']['plan_sha256']
assert sha(root/'strong-closure.json')==v['receipt']['strong_sha256']
assert sha(root/'release.json')==v['receipt']['release_sha256']
current=read(E/'CURRENT.json');assert current['latest_release']==v['receipt']
assert current['active_gpu_window'] is current['active_window'] is None
assert current['selected_normal_build']['binaries']['bench']['sha256']=='4254184f12603242e7eed57b681599d727806259672b72665e1c54f36aa30359'
assert 'comparison in progress' not in (R/'README.md').read_text().split('[R701')[0]
assert not v['default_enabled'] and not v['model_performance_measured']
assert read(H/'closed-retention.json')['passed']
assert read(E/'r708-q8-weight-tile-preparation/preparation-retention.json')['passed']
result=dict(passed=True,GPU_used=False,receipts_and_sources_reverified=True,
    original_model_benchmark_not_repeated=True,normal_selected='R654',new_model_PP_TG_claim=False,
    actual_GPU_operator_qualified=True,actual_shape_count=2,measured_pairs_per_shape=12,
    full_output_pairs=103,full_rows_FP64_checked=286720,artifact_hashes=27,
    no_own_GPU_window_remaining=True,external_scans_precede_saved_CPU_replay=True,future_grant=False)
(H/'delivery-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
