# SPDX-License-Identifier: MIT
from pathlib import Path
import datetime,hashlib,json,re,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2]
def load(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
build=load(H/'bound-build-receipt.json');calls=load(H/'host-call-proof.json')
assert build['passed']and calls['passed']and len(calls['static_host_call_edges'])==14
assert load(H/'bound-audit-complete-run/result.json')['exit_code']==0
assert load(H/'audit-calls-accepted-exit.json')['actual_exit_code']==0
assert load(H/'CPU-physical-logical-run/result.json')['exit_code']==0
log=(H/'physical-logical-ctest.log').read_text();names=re.findall(r'^\d+/2 Test #\d+: (\S+).*\bPassed\s+[0-9.]+ sec$',log,re.M)
assert set(names)=={'q2-panel-model-normal','q2-panel-model-sanitized'}and len(names)==2
for f,d in build['source_dependency_sha256'].items():assert sha(R/f)==d,f
for v in list(build['binaries'].values())+list(build['archives'].values()):assert sha(R/v['path'])==v['sha256']
parent=load(H.parent/'r509-hc-moe-normal-delivery-preparation/build-receipt.json')
for v in parent['binaries'].values():assert sha(R/v['path'])==v['sha256']
runs=['CPU-accepted-run','CPU-final-run','CPU-shared-reserve-run','CPU-physical-logical-run','build-run','link-run','shared-reserve-build-run','bound-build-run','bound-audit-run','bound-audit-complete-run']
peak=max(v for n in runs for v in load(H/n/'result.json')['peak_c'].values())
implementation=['include/lie/qwen_q2_panel_model.h','src/models/qwen_q2_panel_model.c','adapters/hip/qwen-q2-panel-model.inc','adapters/hip/qwen-q2-panel-executor.inc','adapters/gufo-state/qwen-q2-weight-panel-model-candidate-edits.json','tests/test_qwen_q2_panel_model.cpp','tools/qualification/q2_panel_model/CMakeLists.txt','cmake/qwen-matrix.cmake','CMakeLists.txt']
# Preserve text/metadata,including failures;module files remain locally pinned
# and derivable from the retained objects rather than duplicated in Git.
evidence={str(p.relative_to(H)):sha(p)for p in H.rglob('*')if p.is_file()and p.suffix in ('.py','.json','.jsonl','.log','.asm')}
report=R/'docs/development/validation/qwen-q2-panel-model-preparation-2026-10-29.json'
record=dict(schema='synapse-lie.q2-panel-model-preparation.v1',state='PRIVATE_SHARED_HOST_BINDING_PASS_MODEL_GPU_GATE_PENDING',passed=True,parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),implementation_sha256={p:sha(R/p)for p in implementation},source_dependency_sha256=build['source_dependency_sha256'],source_dependencies_pinned=len(build['source_dependency_sha256']),binaries=build['binaries'],archives=build['archives'],all_five_CPP_class_users_recompiled_with_current_headers=True,recompiled_adapter_instruction_object_byte_identical=True,shared_bench_server_captured=True,static_host_call_edges=14,static_call_proof_sha256=sha(H/'host-call-proof.json'),actual_GPU_launch_verified=False,private_model_caller_bound=True,normal_model_caller_bound=False,all36_parent_GPU_images_byte_exact=True,additional_qualified_image_sha256=build['additional_image_sha256'],saved_numerical_object_sha256=build['saved_R549_numerical_object_sha256'],numerical_or_shader_rebuilds=0,shared_hip_fatbin_sha256=build['hip_fatbin_sha256'],stored_source_K=768,logical_consumer_K=640,explicit_C17_source_geometry_validator=True,initial_unqualified_source_geometry_assumption_corrected_before_GPU=True,model_prepare_once_after_executor_allocation=True,all48_shapes_checked_before_allocation=True,full_requested_context_session_memory_reserved=True,deferred_scratch_reserved=True,existing_C17_memory_reserve_reused=True,executor_borrow_retired_after_successful_resource_close=True,original_live_session_close_guard_retained=True,unsupported_native_fallback_preserved=True,accepted_consumer_failure_never_retried_natively=True,CPU_CTest_groups=2,ASan_UBSan_LSan_passed=True,CPU_fixture_uses_literal_owned_model_and_executor_bodies=True,CPU_fixture_uses_synthetic_metadata_and_addresses=True,full48_pack_and_consumer_bindings_checked=True,partial_open_pack_and_close_failure_retention_checked=True,model_memory_fit_qualified=False,model_load_latency_measured=False,model_peak_memory_measured=False,model_performance_assessed=False,model_inference=False,quality_assessed=False,GPU_used=False,normal_default_changed=False,normal_selected='R509/R520 unchanged',MTP_optimization_paused=True,local_GPU_masked=True,local_nice=10,local_max_build_jobs=2,local_CPU_limit_C=98,local_peak_C=peak,evidence_root=str(H.relative_to(R)),evidence_sha256=evidence,retained_failures={'initial_CPU_compile_exit':load(H/'CPU-run/result.json')['exit_code'],'initial_archive_assertion_exit':load(H/'build-run/result.json')['exit_code'],'bound_audit_destination_exit':load(H/'bound-build-run/result.json')['exit_code'],'missing_dependency_audit_exit':load(H/'bound-audit-run/result.json')['exit_code'],'relocation_only_close_reader_exit':load(H/'audit-calls-first-exit.json')['actual_exit_code'],'demangled_symbol_selector_exit':load(H/'audit-calls-final-exit.json')['actual_exit_code']},leases=[],future_grant=False,next='Fresh bounded original-Q2 model admission using the bound R553 clients. Verify48real model packs/borrowed consumer launches,load/preparation/peak memory and normal closure;compare canonical C1 AR/noMTP PP2048/chunk2048/TG128 through256K before normal promotion. Retain every warm/slow sample and the R551 resident benefit.',provenance='First-party MIT C17 model budget/typed binding and transitional C++ glue. Existing Gufo f783fedb numerical consumer retained byte-exact under third_party/gufo/qwen-q2-weight-panel.json;no new quantization or narrowing.')
save(report,record)
p=H.parent/'CURRENT.json';c=load(p);assert c['active_gpu_window']is None and not c['owned_gpu_work_remaining']
assert c['latest_release']['label']=='lie-q2-weight-panel-20261029-r551'
c['previous_goal_turn_classification']='progress: R552 bounded shared C17 mirror owner implemented,qualified and committed bd60e22ca'
c['current_goal_turn_classification']='progress: R553 actual shared model binding built and host/source-qualified;explicit physical/logical K corrected before GPU;original-model GPU performance gate remains'
c['last_goal_turn_classification']=c['current_goal_turn_classification']
c['latest_completed_block']='R553 private shared model/forward/retirement binding;three client builds,2CPU/sanitizer groups,207source dependencies and14static call edges pass;no GPU/model throughput yet'
c['current_work']=record['next'];c['next']=record['next'];c['next_action']=record['next'];c['next_available_safe_action']=record['next']
c['q2_panel_model_binding']=dict(record=str(report.relative_to(R)),sha256=sha(report),state=record['state'],binaries=build['binaries'],normal_default_changed=False)
c['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(p,c)
print('R553 model binding published:3private clients,37exact images,207source dependencies,14static calls;no GPU/default claim')
