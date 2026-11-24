# SPDX-License-Identifier: MIT
"""Match the observed model pointer envelope to the controlled R688 layouts."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
s=read(root/'strong-closure.json');review=read(root/'independent-review.json');release=read(root/'release.json')
assert v['passed']and v['exact_CPU_replay']and v['external_passed']and review['passed']
assert sha(H/'window-plan.json')==sha(root/'plan.json')==s['plan_sha256']
assert sha(root/'strong-closure.json')==v['strong_sha256']and sha(root/'release.json')==v['release_sha256']
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==48
assert read(H/'independent-exact-CPU-replay.json')['identical_to_frozen_review']
assert review['metadata_events']==72 and review['actual_original_model_frontiers']==2
records=[];arms=[]
for index,run in enumerate(review['runs']):
 assert run['case']==p['cases'][index]and run['candidate']is bool(index)
 data=run['loan_metadata'];assert data['events']==36 and len(data['records'])==36
 for row in data['records']:
  records.append(dict(case=run['case'],candidate=run['candidate'],sequence=row['sequence'],
   rows=row['rows'],m=row['m'],k=row['k'],weights=row['weights'],input=row['input'],output=row['output'],stream=row['stream'],
   weights_mod256=row['weights']%256,input_mod256=row['input']%256,output_mod256=row['output']%256,
   weights_bytes=row['weights_bytes'],input_bytes=row['input_bytes'],output_bytes=row['output_bytes']))
 arms.append(dict(case=run['case'],candidate=run['candidate'],events=36,origin_counts=data['origin_counts'],
  unique_weights=data['unique_weights'],unique_inputs=data['unique_inputs'],unique_outputs=data['unique_outputs'],
  unique_streams=data['unique_streams'],all_payloads_aligned256=data['all_recorded_payloads_aligned256'],
  all_match_guarded_fixture=data['all_match_R683_guarded_origins']))
matched=all(arm['all_payloads_aligned256']for arm in arms)
decision='ACTUAL_MODEL_PAYLOADS_MATCH_ALIGNED_COMPONENT'if matched else'ACTUAL_MODEL_ORIGINS_CAPTURED_REQUIRE_MATCHED_FIXTURE'
component=read(E/'r688-output-origin-component/result.json')
assert component['passed']and component['decision']=='COMPONENT_ALLOCATION_ORIGIN_REVERSES_VARIANT_RANKING'
peaks={}
for path in root.glob('*.observations.json'):
 for row in read(path):
  for key,value in row['sensors'].items():
   if '/temp'in key and key.endswith('_input'):peaks[key]=max(peaks.get(key,0),value/1000)
assert peaks and max(peaks.values())<=100
driver=read(H/'actual-window-driver-result.json');assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
result=dict(passed=True,decision=decision,actual_original_model_requests=2,metadata_events=72,arms=arms,
 actual_C17_loans_verified=True,actual_model_payload_origins_observed=True,
 actual_allocation_base_or_tensor_names_queried=False,GPU_values_read=False,
 source_values_or_precision_changed=False,numerical_or_executor_rebuild=False,
 all38_GPU_images_and_original_archives_preserved=True,actual_selected_images_verified=True,
 fresh_per_dispatch_kernel_trace_claimed=False,physical_inputs_and_native_first_outputs_verified=True,
 performance_assessed=False,new_model_PP_TG=False,quality_assessed=False,
 R688_layout_matching_actual_model='aligned'if matched else'mixed;see actual origin_counts',
 R688_guarded_operator_latency_delta_percent=component['by_origin']['guarded']['latency_delta_percent'],
 R688_aligned_operator_latency_delta_percent=component['by_origin']['aligned']['latency_delta_percent'],
 R683_guarded_component_win_not_a_model_gain=True,
 numerical_results_or_raw_timings_invalidated=False,hardware_transaction_cause_proven=False,
 full_R685_loss_attributed_solely_to_alignment=False,
 artifact_hashes_verified=48,exact_saved_CPU_replay=True,external_two_scans_passed=True,
 external_scans_precede_CPU_replay=True,extra_post_replay_scan_claimed=False,
 plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
 released_at=release['released_at'],original_driver_exit=0,original_driver_elapsed_s=driver['elapsed_s'],peaks_C=peaks,
 selected_normal='R654',normal_default_changed=False,private_complete_tile_model_OFF=True,
 MTP_optimization_paused=True,waived_leases=[],waived_ports=[],owned_GPU_work_remaining=False,future_grant=False,goal_complete=False,
 next='Use the observed allocation envelope in future plain-output performance qualifiers while preserving guarded numerical cases and all old evidence. Return to the larger current SSM/Q8 stage: audit named-register lookahead readiness and actual machine-code waits before a distinct same-arithmetic candidate. No unchanged full-tile model retry or fitted context cutoff.')
(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
with(H/'loans.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
print(json.dumps(dict(passed=True,decision=decision,arms=arms,hashes=48,new_model_performance=False)))
