# SPDX-License-Identifier: MIT
"""Publish the shared model binding without claiming any original-model GPU run."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
b=read(H/'build-receipt.json');key=read(H/'linked-residency-proof.json');tests=read(H/'host-tests.json')
assert b['passed']and key['passed']and tests['passed']and tests['CTests']==16
assert read(H/'host-r2-thermal/result.json')['exit_code']==0
assert read(H/'build-r4-thermal/result.json')['exit_code']==0
assert read(H/'linked-thermal/result.json')['exit_code']==0
assert read(H/'host-thermal/result.json')['exit_code']==8
assert read(H/'build-thermal/result.json')['exit_code']==1
assert read(H/'build-r2-thermal/result.json')['exit_code']==1
assert read(H/'build-r3-thermal/result.json')['exit_code']==1
for source,digest in b['source_sha256'].items():assert sha(R/source)==digest,source
for source,digest in key['source_sha256'].items():assert sha(R/source)==digest,source
for pin in [*b['binaries'].values(),*b['archives'].values(),b['qualified_object'],b['bound_qualified_object'],b['host_residency_object']]:assert sha(R/pin['path'])==pin['sha256']
B=R/'build/attention-tagged-model-r714';T=R/'build/attention-tagged-model-contract-r714'
parent=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
for pin in [*parent['binaries'].values(),*parent['archives'].values()]:assert sha(R/pin['path'])==pin['sha256']
for name in ['device_model.cpp.o','engine.cpp.o']:
 assert subprocess.check_output(['ar','p',R/parent['archives']['model']['path'],name])==subprocess.check_output(['ar','p',R/b['archives']['model']['path'],name])
for folder,count in [('attention-tagged-model-contract-r714',11),('attention-legacy-model-contract-r714',5)]:
 log=(R/'build'/folder/'Testing/Temporary/LastTest.log').read_text();assert log.count('Test Passed.')==count
for path in [T/'executor.cpp',T/'executor.cpp.native']:
 assert path.is_file()
assert sha(T/'executor.cpp.native')=='61c3606d9920b7af46729289b73f22898f57bfcbda8ecf211c203c7e0037dbd7'
record=dict(passed=True,CPU_only=True,GPU_used=False,actual_original_model_requests=0,
 build_receipt=str((H/'build-receipt.json').relative_to(R)),build_receipt_sha256=sha(H/'build-receipt.json'),
 host_tests_sha256=sha(H/'host-tests.json'),actual_linked_bridge_proof_sha256=sha(H/'linked-residency-proof.json'),
 CTests=16,legacy_C17_wave_policy_preserved=True,source_sha256=b['source_sha256']|key['source_sha256'],
 native_executor_source_sha256=sha(T/'executor.cpp.native'),private_executor_source_sha256=sha(T/'executor.cpp'),
 selected_normal='R654',selected_HC_panel_source_and_flags_preserved=True,exactly_two_canonical_executor_edits=True,
 normal_37_whole_images_exact=True,qualified_R713_image_exact=True,shared_frontend_fatbin=True,
 all_borrowed_arguments_and_failures_preserved=True,host_residency_key_is_handle_address=True,
 actual_stored_stub_key_mutant_rejected=True,model_caller_built_and_linked=True,
 model_caller_GPU_execution_verified=False,model_PP_TG_measured=False,default_enabled=False,
 initial_source_recipe_and_incremental_build_failures_retained=True,
 clean_full_product_build_claimed=False,MTP_optimization_paused=True,future_grant=False)
validation=R/'docs/development/validation/qwen-attention-qk-tagged-model-preparation-r714-2026-11-01.json'
validation.write_text(json.dumps(record,indent=2)+'\n')
report='''<!-- SPDX-License-Identifier: MIT -->
# R714: compact-tag attention bound to the shared model core

The R713 positive is now built into one private shared C17 model path used by
bench,server and captured bench. There is no new original-model GPU run or PP/TG
result at this preparation checkpoint. Normal R654 stays selected,MTPpaused.

The C17 request/region planner is shared with the existing wave-staging model
entry; the latter retains its late-only predicate. The new entry admits sparse
ordinary PP2048 at both native early/late regimes. Its request requires exact
24/2 heads,d256,ratio4,active row/capacity bounds and the2048-word workspace.
AR,MTP,speculation,vision,last-only,tails and unsupported shapes retain the old
source route. Native bitmap fallback remains part of the exact R713 algorithm.
This is a semantic envelope,not a threshold fitted to timing observations.

Two reversible edits in the one transitional executor connect that owner.
Declared active Q/gate/K/V/mask/output loans and the ordered stream are preserved.
An accepted enqueue/binding/residency failure returns failure without retrying
another producer. OFF and ON use the same binary and query the same retained
candidate module before the native/private choice. No temporary allocation,
new synchronization,host model arithmetic or session layout change is added.

The actual public CMake runtime host/import targets build the C17 region owner,
submission,legacy plan proxy and host-only residency bridge. The executor is
compiled with the exact selected normal flags plus the one private definition.
The selected HC-panel source/headers/default and class owners are preserved.
All other archive members remain exact; the common C17 additions resolve once
from core in all three frontend links. Matrix archive and normal37 complete
GPU images stay exact. The added image is exactly the R712/R713 saved object,
with only two compiler-generated host handle names aliased by objcopy. Neither
the native nor private numerical object is recompiled. All three products have
the same complete38-image fatbin. This is an incremental controlled composition,
not a claim of a clean full-product rebuild.

Sixteen normal/ASan/UBSan/LeakSanitizer CTests pass:11new/model/region/residency/
source tests and five preserved wave-staging tests. They check shared spans,
real-entry argument recording,phase refusals,sticky errors,early/late/null HIP
handle boundaries and source inversion/isolated feature envelopes. An actual
linked HIP-call interceptor additionally verifies both saved handle addresses
and error propagation; a compiled stored-stub-key mutation is rejected with
SIGABRT(-6),retained as expected negative evidence. These are CPU tests,not GPU
launch proof. The numerical objects have the separate full R713 GPU gate.

Failures are retained with their original status/source/logs: the first source
recipe named a nonexistent old helper; a retained-source checksum then caught
use of the obsolete pre-HC-panel executor before any build; public runtime
inventory exposed a root-only matrix-target assumption; the first link exposed
the absent C17 region owner in the incremental old archive. Corrected source,
current normal lineage,actual core target and explicit region-owner import pass.
No GPU/model job,remote stage or numerical rebuild occurred in those failures.

Next is a fresh bounded original-Q2 shared-core corpus-walk comparison:
PP2048/chunk2048/TG128,C1AR/noMTP,unchanged physical IDs/cache/checkpoint policy,
through256K with both orders,full outputs,actual early/late kernel geometry and
both loaded images. Retain small gains and the identical256K operator loss;
no fitted cutoff or default promotion is made by this preparation.
'''
path=D/'ATTENTION-QK-TAGGED-MODEL-PREPARATION-R714.md';path.write_text(report)
(H/'publication-check.json').write_text(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,build_receipt_sha256=sha(H/'build-receipt.json'),validation_sha256=sha(validation),report_sha256=sha(path)),indent=2)+'\n')
provenance=read(R/'third_party/gufo/qwen-attention-qk-tagged.json')
provenance.update(model_caller_connected=True,model_caller_built_and_linked=True,model_caller_GPU_execution_verified=False,
 caller='Shared executor ordinary_indexer_prefill -> lie_qwen_attention_tagged_model_submit -> exact native/private enqueue',
 shared_C17_request_owner='src/models/qwen_attention_model.c',
 model_preparation=str(validation.relative_to(R)),default_enabled=False,model_performance_measured=False)
(R/'third_party/gufo/qwen-attention-qk-tagged.json').write_text(json.dumps(provenance,indent=2)+'\n')
current=E/'CURRENT.json';(H/'CURRENT-before.json').write_bytes(current.read_bytes());c=read(current)
c.update(latest_completed_block='R714 shared-core compact-tag model caller built and linked;16 CPU/sanitizer tests and actual HIP key interceptor pass. R713 operator positives retained;new model GPU gate pending,normalR654 selected.',
 optimization_status='active_goal;normalR654selected;R714model_binding_complete;model_GPU_gate_next;MTPpaused')
c['latest_attention_qk_tagged_model_preparation']=dict(label='R714',passed=True,CPU_only=True,validation=str(validation.relative_to(R)),model_caller_GPU_execution_verified=False)
c['next']='Freeze and run the fixed original-Q2 shared-core PP2048/TG128 C1 AR comparison through256K;verify both early/late dispatch and unchanged other routes. Retain identical256K counterevidence;no fitted cutoff.'
for key in ['next_action','next_available_safe_action']:c[key]=c['next']
current.write_text(json.dumps(c,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_CTests=16,GPU_used=False,model_GPU_gate_pending=True)))
