# SPDX-License-Identifier: MIT
"""Reconcile immutable sources, full saved evidence, selected products and delivery records."""
import ast
import base64
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda path:json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,value):
    with path.open('x')as f:f.write(json.dumps(value,indent=2)+'\n')

p=read(H/'window-plan.json');want=sha(H/'window-plan.json');run=H/p['label']
assert want==(H/'window-plan.sha256').read_text().strip()
for key in ['source_sha256','analysis_source_sha256']:
    for name,digest in p[key].items():assert sha(R/name)==digest,name
for name,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][name],name
for name,item in read(H/'method-sources.raw.json').items():
    assert hashlib.sha256(base64.b64decode(item['base64'])).hexdigest()==item['sha256']
for item in read(H/'withdrawn-r585-records.raw.json').values():
    assert hashlib.sha256(base64.b64decode(item['base64'])).hexdigest()==item['sha256']
v,replay=read(H/'verification.json'),read(H/'independent-exact-CPU-replay.json')
assert v['passed']and v['external_passed']and replay['passed']
assert replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
external=read(H/v['external_record']);assert external['passed']and len(external['scans'])==2
strong,release=read(run/'strong-closure.json'),read(run/'release.json')
assert sha(run/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(run/'release.json')==v['release_sha256']==external['release_sha256']
assert strong['passed']and release['passed']and not release['future_grant']
for name,digest in strong['artifact_hashes'].items():
    file=R/p['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else run/name
    assert sha(file)==digest,name
assert len(strong['artifact_hashes'])==replay['artifact_hashes_verified']==148
assert sha(H/'collected.tar.zst')==v['collection_transport']['archive_sha256']
original=(H/'external-check.py').read_text();corrected=(H/'external-check-r586.py').read_text()
assert corrected.replace(p['label'],p['prior_unstarted_method']['label'])==original
assert sha(H/'external-check.py')==p['external_checker_sha256']
result_path=R/'docs/development/validation/qwen-ssm-q8-buffer-normal8k-2026-10-30.json'
decision_path=R/'docs/development/validation/qwen-ssm-q8-buffer-normal-delivery-2026-10-30.json'
result,decision=read(result_path),read(decision_path)
assert result['passed']and decision['passed']and decision['normal_selected_artifact_changed']
assert decision['normal_delivery_receipt_sha256']==sha(result_path)
assert result['raw_timing_independent_check']['raw_timing_points_checked']==24
assert not decision['normal8K_speedup_established']and not decision['all_context_PP_noninferiority_proven']
assert[x['context']for x in decision['normal8K_both_negative_PP_cells']]==[2048,6144]
assert decision['minimum_gain_cutoff']is None and not decision['post_hoc_context_fit']
assert not decision['task_quality_assessed']and not decision['HTTP_qualification_new']
for name,digest in result['published_sha256'].items():assert sha(R/name)==digest,name
prep=read(R/p['base_preparation_receipt']);current=read(E/'CURRENT.json')
assert current['active_gpu_window']is None and current['active_runtime']is None
assert current['owned_gpu_work_remaining']is False and not current['goal_achieved']
assert current['selected_build']==decision['selected_build']==current['selected_normal_build']['build_root']
assert current['selected_normal_build']['binaries']==prep['binaries']
assert current['selected_normal_build']['normal_GPU_delivery_measured_through']==8192
assert not current['selected_normal_build']['fresh_normal_256K_curve']
for role,prefix in [('bench','binary'),('server','server_binary'),('captured','captured_binary')]:
    item=prep['binaries'][role];assert sha(R/item['path'])==item['sha256']
    assert current['selected_artifacts'][prefix]==str(R/item['path'])
    assert current['selected_artifacts'][prefix+'_sha256']==item['sha256']
assert current['latest_actual_release']['release_sha256']==v['release_sha256']
assert current['selected_artifacts']['delivery_decision']==str(decision_path.relative_to(R))
provenance=read(R/'third_party/gufo/qwen-ssm-q8-native-address.json')['normal_delivery_qualification']
assert provenance['sha256']==sha(decision_path)and provenance['automatic_normal_prefill_enabled']
roadmap=(R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md').read_text()
assert roadmap.count('- [x] Deliver the R580accepted buffer32')==1
assert '- [ ] P01 broader useful fragment reuse/wider-K model delivery remains open.'in roadmap
for file in H.glob('*.py'):ast.parse(file.read_text())
logs={str(path.relative_to(H)):dict(sha256=sha(path),base64=base64.b64encode(path.read_bytes()).decode())
      for path in H.rglob('*')if path.is_file()and path.suffix in ['.log','.stderr']}
put(H/'result-logs.raw.json',logs)
sources={str(path.relative_to(R)):dict(sha256=sha(path),base64=base64.b64encode(path.read_bytes()).decode())for path in H.glob('*.py')}
put(H/'result-sources.raw.json',sources)
checks=dict(passed=True,GPU_used=False,frozen_plan_and_all_source_pins_unchanged=True,
    staged_binaries_and_complete_collected_inventory_verified=148,
    original_frozen_checker_and_error_preserved=True,postrelease_path_only_correction_verified=True,
    exact_frozen_review_replay=True,all_raw24timing_samples_independently_checked=True,
    all_signed_guards_and_both_negative_contexts_retained=True,
    selected_artifact_fields_and_all_three_product_hashes_match=True,
    normal8K_and_diagnostic256K_evidence_scopes_kept_separate=True,
    roadmap_actual_delivery_closed_broader_P01_open=True,
    no_new_quantization_or_AR_dispatch_or_MTP_or_quality_claim=True,
    no_remaining_owned_GPU_work=True,broader_goal_complete=False,
    source_pack_sha256=sha(H/'result-sources.raw.json'),log_pack_sha256=sha(H/'result-logs.raw.json'),
    collected_archive_sha256=sha(H/'collected.tar.zst'),checker_sha256=sha(Path(__file__)))
put(H/'final-checks.json',checks)
print(json.dumps(checks))
