# SPDX-License-Identifier: MIT
"""Record selection only after actual normal delivery and independent publication checks."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
x=read(H/'result.json');p=read(H/'window-plan.json');v=read(H/'verification.json')
assert read(H/'publication-verification.json')['passed']
assert x['passed']and x['normal_automatic_delivery_without_HC_override']
receipt=R/'docs/development/validation/qwen-hc-up-panel-normal8k-r649-2026-10-31.json'
assert read(receipt)['normal_delivery_accepted']==x['retained_benefit_for_normal_delivery']
accepted=x['retained_benefit_for_normal_delivery'];build=read(H.parent/'r648-hc-up-panel-normal-preparation/build-receipt.json')
decision=dict(passed=True,state='NORMAL_PREFILL_DELIVERED'if accepted else'NORMAL_COMPARISON_RETAINED_NOT_SELECTED',
 selected_build='build/hc-up-panel-normal-r648'if accepted else'build/q2-ssm-lds-layout-normal-r627',
 normal_selected_artifact_changed=accepted,normal_delivery_GPU_verified=True,
 measured_normal_through=8192,accepted_same_body_model_envelope_through=262144,
 fresh_normal_256K_curve=False,accepted_full256K_receipt='docs/development/validation/qwen-hc-up-panel-model256k-r647-2026-10-31.json',
 normal8K_PP_delta_percent=x['aggregate']['PP_delta_percent'],normal8K_PP_orders=x['pairs'],
 negative_PP_means=x['negative_PP_means'],negative_in_both_PP_orders=x['PP_negative_in_both_orders'],
 no_diagnostic_HC_override=True,ordinary_AR_dispatch_changed=False,AR_delta_is_noncausal_guard=True,
 quantified_hardware_cause_established=False,minimum_gain_cutoff=None,posthoc_context_cutoff=False,
 additional_HC_mirror_bytes=629145600,original_tensor_bits_preserved=True,
 no_new_quantization_or_precision_narrowing=True,new_HTTP_qualification=False,quality_assessed=False,
 MTP_paused=True,goal_complete=False,future_grant=False)
(H/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
f=H.parent/'CURRENT.json';c=read(f)
c['previous_latest_release_before_R649']=c['latest_release']
c['latest_release']=dict(label=p['label'],plan_sha256=x['plan_sha256'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=x['released_at'],passed=True,artifact_hashes_verified=v['artifact_hashes_verified'],external_retirement_passed=True,exact_CPU_replay=True,leases=[],ports=[],future_grant=False)
c['latest_remote_window']=c['latest_release'];c['owned_gpu_work_remaining']=False;c['runtime']=None
c['latest_completed_block']='R649 actual normal HC delivery:8model commands/review/driver0,all hashes,exact CPU replay,two external scans and every24sample verified'
c['R649_normal_delivery_scope'].update(status='COMPLETE_RELEASED_REPLAYED',GPU_used=True,future_grant=False)
c['r649']=dict(status=decision['state'],report='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-NORMAL8K-R649.md',receipt=str(receipt.relative_to(R)),receipt_sha256=sha(receipt),result_path=str((H/'result.json').relative_to(R)),result_sha256=sha(H/'result.json'),aggregate=x['aggregate'],points=x['points'],pairs=x['pairs'],decision=decision,future_grant=False)
if accepted:
 c['previous_selected_artifacts_R627']=c['selected_artifacts'];c['previous_selected_normal_build_R627']=c['selected']
 c['previous_normal_delivery_R628']=c['normal_delivery'];c['previous_canonical_C1_AR_points_R628']=c['latest_canonical_C1_AR_points']
 c['selected']='R648 automatic original-F16 HC panel accepted by R649;R627 retained;existing SSM/IQ2/defaults preserved'
 b=build['binaries'];c['selected_artifacts']=dict(binary=str(R/b['bench']['path']),binary_sha256=b['bench']['sha256'],server_binary=str(R/b['server']['path']),server_binary_sha256=b['server']['sha256'],captured_binary=str(R/b['captured']['path']),captured_binary_sha256=b['captured']['sha256'],qualification_captured_binary=str(R/p['local_inputs']['qwen-candidate']),qualification_captured_binary_sha256=p['candidate_binary_sha256'],hip_fatbin_sha256=build['hip_fatbin_sha256'],normal_qualification=str(receipt.relative_to(R)),delivery_decision=str((H/'decision.json').relative_to(R)),reference_for_future_experiments='R648 automatic HC accepted by R649normal8K;R627 retained. Full256Ksame numerical-body evidence is R647,not a fresh normal256Kcurve.')
 c['latest_canonical_C1_AR_points']=[dict(context=z['context'],PP_tps=z['candidate']['PP'],AR_tps=z['candidate']['AR'])for z in x['points']]
 c['latest_canonical_C1_AR_points_scope']=dict(label=p['label'],build='build/hc-up-panel-normal-r648',PP=2048,TG=128,chunk=2048,C=1,mode='AR',MTP=False,ctx_max=8192,capacity=262273,rope='yarn2',cache='RAM0/liveOFF/SSD0;temporary snapshotsauto',rates='total tokens / summed phase time;four ABBAwalks/two repetitions per arm',fresh_normal256K_curve=False)
 c['normal_delivery']=dict(candidate='R647 qualified lossless original-F16 HC panel',prepared_by='R648',phase='ordinary_prefill2048_rows',status='DELIVERED',source_and_shared_build_verified=True,actual_normal_GPU_launch_verified=True,normal_delivery_receipt=str(receipt.relative_to(R)),remaining=None)
 c['normal_delivery_pending']=None
 c['r648'].update(actual_normal_GPU_launch_verified=True,normal_artifact_selected=True,selected_R627_unchanged=False,delivery_followup='R649')
 c['r648']['next']='Actual normal delivery completed by R649;source-profile debt remains separately tracked.'
c['next']=c['next_action']=c['next_CPU_action']='Continue existing P05/P01 largest-cost intake from retained full current profile and priced SSM/operator evidence. HC normal delivery comparison complete;preserve all results,existing MTP pause and shared build-profile debt. No new GPU admission or unchanged retry follows.'
f.write_text(json.dumps(c,indent=2)+'\n')
print(json.dumps(dict(passed=True,selected=decision['selected_build'],normal_delivery_accepted=accepted,goal_complete=False)))
