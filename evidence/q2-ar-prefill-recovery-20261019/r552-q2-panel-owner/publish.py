# SPDX-License-Identifier: MIT
import datetime,hashlib,json,subprocess,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):
 d=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):d.update(b)
 return d.hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
proof=read(H/'source-proof.json')
prior=read(R/'docs/development/validation/qwen-q2-weight-panel-preparation-2026-10-29.json')
for p,d in prior['source_sha256'].items():assert sha(R/p)==d,p
proof['retained_R549_source_sha256']=prior['source_sha256']
save(H/'source-proof.json',proof)
ctest=(H/'accepted-ctest.log').read_text()
expected={'q2-panel-owner-shared-build-contract','q2-panel-owner-normal','q2-panel-owner-sanitized','q8-planar-owner-normal','gpu-resources-normal','q8-planar-owner-sanitized','gpu-resources-sanitized'}
def passing(log):
 names=re.findall(r'^\d+/7 Test #\d+: (\S+).*\bPassed\s+[0-9.]+ sec$',log,re.MULTILINE)
 return len(names)==7 and set(names)==expected and '100% tests passed out of 7' in log
assert passing(ctest)
assert not passing(ctest.replace('Passed','Failed',1))
assert not passing(re.sub(r'(Test #\d+: )q2-panel-owner-normal',r'\1unknown-test',ctest,count=1))
commands=read(H/'accepted-commands.json');assert len(commands)==4 and all(c['exit_code']==0 for c in commands)
runs=['first-build-run','regression-run','final-run','accepted-run']
assert all(read(H/n/'result.json')['exit_code']==0 for n in runs)
peak=max(x for n in runs for x in read(H/n/'result.json')['peak_c'].values())
sources=['include/lie/qwen_q2_panel_owner.h','src/models/qwen_q2_panel_owner.c','include/lie/gpu_resources.h','src/gpu_resources.c','tests/test_qwen_q2_panel_owner.c','tests/qwen_q2_panel_owner_build_contract.cmake','tools/qualification/q2_panel_owner/CMakeLists.txt','cmake/qwen-matrix.cmake','CMakeLists.txt']
evidence=['build.py','commands.json','regression.py','regression-commands.json','final.py','final-commands.json','accepted.py','accepted-commands.json','source-proof.json','accepted-ctest.log','accepted-cpp20-header.log','publish.py','publish-first.py','publication-first-failure.log','publication-first-failure.json','publish-second.py','publication-run/result.json','publication-run/command.log','publish-third.py','publication-final-run/result.json','publication-final-run/command.log']
evidence += [n+'/result.json' for n in runs]
report=R/'docs/development/validation/qwen-q2-panel-owner-2026-10-29.json'
out=dict(schema='synapse-lie.q2-panel-owner.v1',state='HOST_OWNER_PASS_MODEL_BINDING_PENDING',passed=True,parent_commit=proof['prior_commit'],source_sha256={p:sha(R/p)for p in sources},C17_owner_compiled=True,CPP20_header_compiled=True,focused_CTests=7,sanitized_executables=3,ASan_UBSan_LSan_passed=True,existing_GPU_resource_and_Q8_owner_regressions_passed=True,shared_build_source_and_receipt_contract_passed=True,bounded_slots=48,bounded_borrows=64,explicit_mirror_byte_budget=True,source_span_must_be_owned=True,source_root_pinned_until_mirror_close=True,original_source_immutability_is_caller_contract=True,publish_after_pack_and_successful_drain=True,duplicate_prepare_does_not_repack=True,seal_prevents_rebinding=True,borrow_owner_generation_ticket_checked=True,close_refuses_live_borrowers=True,failed_allocation_pack_drain_and_release_preserved=True,partial_release_accounting_verified=True,poisoned_source_still_allows_borrow_retirement=True,wrong_thread_and_callback_reentry_refused=True,unsupported_view_does_not_enqueue=True,backend_failure_not_hidden_as_native_fallback=True,per_slot_mirror_bytes=330301440,synthetic_all48_accounted_bytes=15854469120,actual_model_memory_fit_qualified=False,actual_model_load_or_preparation_latency_measured=False,normal_model_caller_bound=False,normal_products_rebuilt=False,numerical_objects_rebuilt=False,numerical_sources_and_saved_objects_unchanged=True,all_original_GPU_resource_functions_byte_exact=True,selected_products=proof['selected_products_unchanged'],normal_default_changed=False,model_inference=False,GPU_used=False,new_GPU_numerics_or_operator_timings=False,model_performance_assessed=False,MTP_optimization_paused=True,local_GPU_masked=True,local_nice=10,local_max_build_jobs=2,local_CPU_limit_C=98,local_peak_C=peak,leases=[],future_grant=False,evidence_root=str(H.relative_to(R)),evidence_sha256={p:sha(H/p)for p in evidence},next='Bind owner to actual model load/executor and graph retirement; reuse the qualified saved consumer, prove native fallback and actual caller, charge load/preparation/peak memory then canonical PP2048/chunk2048/TG128 through256K and ordinary AR guards.',provenance='First-party MIT C17 lifetime policy. Existing original-code layout and saved HIP consumer provenance remain third_party/gufo/qwen-q2-weight-panel.json; no new numerical adaptation.')
save(report,out)
p=H.parent/'CURRENT.json';c=read(p)
assert c['active_gpu_window'] is None and not c['owned_gpu_work_remaining']
assert c['latest_release']['label']=='lie-q2-weight-panel-20261029-r551'
c['previous_goal_turn_classification']='no_progress_status_only; recap inspected existing evidence without implementation or new qualification'
c['current_goal_turn_classification']='progress: implemented and qualified bounded shared C17 Q2 mirror lifetime; actual model binding still pending'
c['last_goal_turn_classification']=c['current_goal_turn_classification']
c['latest_completed_block']='R552 bounded shared C17 original-Q2 panel owner, 7 focused CPU/sanitizer/build tests and C++20 header pass; normal model binding remains open'
c['current_work']=out['next'];c['next']=out['next'];c['next_action']=out['next']
c['q2_panel_owner']=dict(record=str(report.relative_to(R)),sha256=sha(report),state=out['state'],host_lifetime_qualified=True,model_caller_bound=False,normal_default_changed=False)
c['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
save(p,c)
print('R552 published: 7 focused tests; no new GPU/default claim; peak',peak)
