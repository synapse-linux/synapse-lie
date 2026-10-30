# SPDX-License-Identifier: MIT
"""Verify closed IQ2 evidence, signed decisions and unchanged selected products."""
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

p=read(H/'window-plan.json');want=sha(H/'window-plan.json');root=H/p['label']
assert want==(H/'window-plan.sha256').read_text().strip()
for key in ['source_sha256','analysis_source_sha256']:
    for name,digest in p[key].items():assert sha(R/name)==digest,name
for name,digest in p['staged_sha256'].items():assert sha(R/p['local_inputs'][name])==digest,name
v,replay=read(H/'verification.json'),read(H/'remote-full-array-replay.json')
strong,release,review=[read(root/n)for n in ['strong-closure.json','release.json','independent-review.json']]
assert v['passed']and replay['passed']and strong['passed']and release['passed']and review['passed']
assert strong['plan_sha256']==release['plan_sha256']==review['plan_sha256']==want
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']and not release['future_grant']
assert len(strong['commands'])==9 and all(x['actual_exit_code']==0 for x in strong['commands'])
assert strong['independent_review_exit_code']==0 and len(strong['artifact_hashes'])==v['artifact_hashes_verified']==360
assert replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified']==strong['artifact_hashes']
assert replay['full_array_cpu_replay']=={key:value for key,value in review.items()if key!='plan_sha256'}
assert len(replay['raw_arrays'])==5 and sum(x['bytes']for x in replay['raw_arrays'].values())==11487047441
assert read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==0
assert v['raw_arrays_retained_remote']and not v['raw_arrays_collected_locally']
for name,digest in strong['artifact_hashes'].items():
    if not name.endswith('/arrays.bin.gz'):assert sha(root/name)==digest,name
external=read(H/'external-check.json');assert external['passed']and len(external['scans'])==2
assert external['release_sha256']==v['release_sha256']
assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
assert read(H/'external-check-exit.json')['actual_exit_code']==0
assert read(H/'initial-metadata-timeout.json')['actual_collection_exit_code']==1
assert read(H/'metadata-resume-contract.json')['exact_full_array_replay_body_reused']
assert read(H/'metadata-zstd-transfer-exit.json')['actual_exit_code']==0
assert sha(H/'metadata.tar.zst')==v['metadata_archive_sha256']
assert read(H/'collection-resume-thermal/result.json')['exit_code']==0
record_path=R/'docs/development/validation/qwen-iq2-weight-address-component-2026-10-30.json'
record=read(record_path);decision_path=R/'docs/development/validation/qwen-iq2-weight-address-decision-2026-10-30.json';decision=read(decision_path)
assert decision['qualification_sha256']==sha(record_path)and decision['publication_kept_exact']
assert decision['global32']['component_positive_retained']and decision['global32']['model_integration_warranted']
assert decision['global32']['faster_pairs']==9 and len(decision['global32']['unfavorable_order_strata_retained'])==1
assert not decision['global32']['all_order_strata_faster']and not decision['global32']['model_throughput_assessed']
assert decision['buffer32']['private_OFF']and not decision['buffer32']['model_integration_warranted']
assert decision['minimum_gain_cutoff']is None and not decision['post_hoc_context_fit']
assert not decision['normal_selected_artifact_changed']and decision['MTP_optimization_paused']
for name,digest in record['published_sha256'].items():assert sha(R/name)==digest,name
current=read(E/'CURRENT.json');assert current['active_gpu_window']is None and current['active_runtime']is None
assert not current['owned_gpu_work_remaining']and current['selected_build']=='build/q2-ssm-q8-buffer-normal-r584'
for artifact in current['selected_normal_build']['binaries'].values():assert sha(R/artifact['path'])==artifact['sha256']
assert not current['goal_achieved']and not current['goal_complete']
assert current['latest_actual_release']['release_sha256']==v['release_sha256']
assert current['r587']['decision_sha256']==sha(decision_path)
provenance=read(R/'third_party/gufo/qwen-iq2-weight-address.json')['GPU_component_qualification']
assert provenance['sha256']==sha(decision_path)and not provenance['normal_default_changed']
for path in H.glob('*.py'):ast.parse(path.read_text())
sources={str(path.relative_to(R)):dict(sha256=sha(path),base64=base64.b64encode(path.read_bytes()).decode())for path in H.glob('*.py')}
put(H/'final-sources.raw.json',sources)
logs={str(path.relative_to(H)):dict(sha256=sha(path),base64=base64.b64encode(path.read_bytes()).decode())for path in H.rglob('*')if path.is_file()and path.suffix in ['.log','.stderr']}
put(H/'final-logs.raw.json',logs)
put(H/'final-checks.json',dict(passed=True,GPU_used=False,model_inference=False,
    frozen_plan_sources_and_staged_clients_unchanged=True,original_numerical_objects_reused=True,
    original_full_oracles_and_exact_replay_preserved=True,all360hashes_checked_before_after_replay=True,
    raw_archives_remote_only=True,raw_archive_count=5,all_signed_samples_and_opposed_stratum_retained=True,
    global32_small_positive_model_gate_pending=True,buffer32_negative_private_OFF=True,
    no_arbitrary_gain_floor_or_posthoc_context_fit=True,
    original_gzip_timeout_retained_and_metadata_only_recovery_passes=True,
    no_extra_GPUwork_or_checker_relaxation_for_transfer_recovery=True,
    normal_selected_products_and_MTPpause_unchanged=True,no_owned_GPU_or_CPU_work_remaining=True,
    goal_complete=False,source_pack_sha256=sha(H/'final-sources.raw.json'),log_pack_sha256=sha(H/'final-logs.raw.json'),
    checker_sha256=sha(Path(__file__))))
print(json.dumps(dict(passed=True,selected_normal_unchanged=True,global32_small_positive_retained=True,buffer32_OFF=True)))
