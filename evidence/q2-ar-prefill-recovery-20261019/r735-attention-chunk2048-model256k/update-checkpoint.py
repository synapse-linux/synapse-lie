# SPDX-License-Identifier: MIT
"""Record a verified live model scope without claiming a completed benchmark."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');o=read(H/'live-1.stdout.json');assert o['supervisor_live_exact']and o['all_KFD_clients_owned']and o['KFD']and not o['release_present']
assert o['plan_sha256']==sha(H/'window-plan.json')and o['admission']['plan_sha256']==o['plan_sha256']
B=E/'r733-attention-chunk2048-model-input-fix';post=read(B/'post-release-static-review.json');assert post['passed']and post['original_frozen_build_gate_passed']is False
ad=o['admission'];snapshot=dict(label=p['label'],plan_sha256=o['plan_sha256'],admitted_at=ad['at'],remote_supervisor_pid=ad['supervisor_pid'],remote_supervisor_start_ticks=ad['supervisor_start_ticks'],observed_at=o['observed_at'],observation_sha256=sha(H/'live-1.stdout.json'),tool_session_id=41070,status='admitted_and_running_at_observation',model_GPU_client_owned=True,current_case='profile-control-262144',completed_commands=len(o['command_exits']),model_PP_TG_result_complete=False,future_grant=False)
record=dict(passed=True,scope='Completed host/model binding;actual new model test live at recorded observation',GPU_inference_completed=False,
 actual_host_CTests=18,all105_parent_link_inputs_exact=True,executor_and_all_other_model_members_exact=True,all38_selected_GPU_images_exact=True,exact_qualified_R730_candidate_imported=True,shared_three_frontend_fatbin=True,numerical_objects_recompiled=False,normal_R718_changed=False,
 original_build_gate_passed=False,original_build_and_review_failures_retained=True,independent_post_release_static_review_passed=True,post_release_static_review_sha256=sha(B/'post-release-static-review.json'),
 complete_model_scope=snapshot,full_benchmark_complete=False,full_contexts_required=128,whole_window_seconds=12000,CPU_limit_C=100,
 model_protocol=dict(ordinary_AR=True,MTP=False,physical_frontiers='Every2048tokens from2048to262144',PP=2048,chunk=2048,TG=128,C=1,restore='auto',RAM_MB=0,live_cache=False,temporary_snapshot_policy_unchanged=True,warmup_walks=2,measured_ABBA_walks=4,diagnostic_profiles=2),future_grant=False)
(H/'binding-checkpoint.json').write_text(json.dumps(record,indent=2)+'\n');(R/'docs/development/validation/qwen-attention-chunk2048-model-preparation-r733-2026-11-05.json').write_text(json.dumps(record,indent=2)+'\n')
report='''<!-- SPDX-License-Identifier: MIT -->
# R735: frozen complete original-Q2 model comparison

The model test is admitted and its supervisor and descendant GPU client were
verified live at the observation below. This is not a completed result. No new
PP/TG, model quality or default promotion is claimed.

The same exact private binary/path compares the retained R718 tagged attention
with the exact R728/R730 complete-chunk specialization. Both target images are
materialized in both arms. The shared C17 request/view owner requires explicit
ordinary-prefill semantics; the original executor, all other model members and
all 38 selected GPU images remain exact. The candidate is imported without
numerical recompilation. [Actual host/link checks and retained failures](ATTENTION-CHUNK2048-MODEL-PREPARATION-R733.md).

The canonical protocol is original Qwen Q2, C1 ordinary AR/no MTP,
PP2048/chunk2048/TG128, all 128 physical frontiers from 2K through 256K,
capacity262273/Yarn2, RAM0/liveOFF/SSD0, unchanged restore/temporary-snapshot
policy. Two separate 256K/TG1 diagnostic traces precede two complete process
warmups and four complete measured ABBA walks. All 768 full output-ID streams,
actual early/late target calls, unrelated counts/geometry and loaded target
images must pass review. Warmups and profiles are not throughput samples.
CPU100C,900s/profile,1500s/walk,12000s whole,stop first failure;the keeper owns
collection/review,retirement,strong closure and release. External verification
and exact CPU replay follow. Owner-waived leases=[]/ports=[],no future grant.

R734 stopped locally before spawning SSH with E2BIG:156482-byte source cannot
fit in one shell argument. No R734 remote stage or inference occurred. R735
reuses the exact successful R720 framed-stdin launcher,not a new transport or
benchmark protocol. Its local checks pass53scope controls,six streaming-stage
controls,eight trace mutations and19fresh-state controls. A real saved R720
selected trace and full128-frontier walk are replayed on CPU;that is reader
qualification,not new GPU execution.

## Saved live observation

'''
report+=f"Plan `{snapshot['plan_sha256']}`;admission `{snapshot['admitted_at']}`;supervisor `{ad['supervisor_pid']}/{ad['supervisor_start_ticks']}`.\n\n"
report+=f"At `{snapshot['observed_at']}`,that exact supervisor is live,KFD clients{o['KFD']}belong to its descendant chain,and no release exists. Completed commands:{len(o['command_exits'])}/8. No later state is inferred from this checkpoint.\n\n"
report+='''A transient observation timeout must re-poll the same handle or remote
identity;it is not evidence of failure and must not start another run. Normal
R718 remains selected,MTPoptimization paused,the PP2300/ordinaryAR37 objective
is open. The next action is to finish this exact scope and publish every
context/order/sample and loss before deciding admission.
'''
(D/'ATTENTION-CHUNK2048-MODEL256K-R735-PLAN.md').write_text(report)
pth=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=pth.read_text();old='- [ ] If supported,bind the exact object through the ordinary-prefill shared\n      C17model owner and measure original-model PP2048/TG128 before admission.\n      Broader PP2300/AR37 remains open;Q8/IQ2/dense families are not finished.';new='- [ ] Bind the exact object through the ordinary-prefill shared C17model\n      owner and measure original-model PP2048/TG128 before admission. Binding\n      is complete:R73318host/sanitizer/actual handle CTests,unchanged executor\n      and all38selected images;original review-format failure retained,\n      independent797hash/post-release artifact audit passes. R735complete\n      128frontier model scope is admitted and observed live;final PP/TG,\n      review/release/replay are still pending.\n      [Scope and checks](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-CHUNK2048-MODEL256K-R735-PLAN.md).\n      Broader PP2300/AR37 remains open;Q8/IQ2/dense families are not finished.';assert old in s;s=s.replace(old,new,1);pth.write_text(s)
pth=R/'docs/PROGRESS.md';s=pth.read_text();s='''## 2026-11-05 — shared C17 chunk caller linked; full model scope R735 live

The exact R730 numerical candidate is imported through the existing C17
ordinary-prefill request/view owner. The R718executor and every other original
model member remain exact;all three frontends share39GPUimages,all38selected
images preserved. Local16normal/sanitized checks and remote18CTests including
actual linked handle-address interception pass. R731link/R732package failures
remain failed. R733compile/link/tests0 but frozen review1 from CTest spacing;
independent post-release18record/797hash/image/archive audit passes without
rebuild or retrospective window pass.

R734launch fails locally with E2BIG before SSH. R735uses the exact qualified
R720stdin bootstrap and is admitted with live exact supervisor/owned KFD
client verified. Complete128frontier C1AR/noMTP PP2048/chunk2048/TG128 protocol:
two profiles,two full warmups,four full ABBA walks. Final PP/TG/review/release
remain pending;normalR718 selected,MTPpaused. No second GPU window or new
throughput claim. [Frozen scope and saved live observation](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-CHUNK2048-MODEL256K-R735-PLAN.md).

'''+s;pth.write_text(s)
lead='''## R733 binding complete; R735 full-model comparison in progress

[R733](ATTENTION-CHUNK2048-MODEL-PREPARATION-R733.md) links the qualified
R730 candidate through the shared C17 phase/view owner. The executor and all
38 selected images stay exact;three frontends share39images. All18host/
sanitizer/actual handle tests pass;the original CTest-format review failure
is retained separately from the independent post-release797hash/static pass.
[R735](ATTENTION-CHUNK2048-MODEL256K-R735-PLAN.md) is admitted and observed
live under the canonical full128frontier model scope. No completed new model
PP/TG or promotion yet;normalR718 selected,MTPpaused. R730below remains the
latest completed GPU operator result,R720the latest completed model curve.

'''
pth=D/'LATEST-EXPERIMENT-TESTS.md';s=pth.read_text();anchor='# Latest Qwen kernel experiments: actual tests and open gates\n\n';assert anchor in s;pth.write_text(s.replace(anchor,anchor+lead,1))
pth=D/'README.md';s=pth.read_text();anchor='**Current tests and results:** [latest experiment test ledger](LATEST-EXPERIMENT-TESTS.md).\n';assert anchor in s;s=s.replace(anchor,anchor+'[R733 shared C17 binding](ATTENTION-CHUNK2048-MODEL-PREPARATION-R733.md) is complete;\n[R735 full-model scope](ATTENTION-CHUNK2048-MODEL256K-R735-PLAN.md) is admitted\nand observed live. Final model results are pending.\n',1);pth.write_text(s)
c=read(E/'CURRENT.json');c['active_gpu_window']=snapshot;c['active_window']=snapshot;c['owned_gpu_work_remaining']=True;c['active_runtime']=dict(label=p['label'],pid=ad['supervisor_pid'],start_ticks=ad['supervisor_start_ticks'],observed_at=o['observed_at'],tool_session_id=41070)
c['latest_completed_block']='R733shared C17model binding complete;18actualCTests/797hash/post-release static audit pass,original failures retained. R735full256K model gate is live,not completed.'
c['latest_chunk_model_preparation']=dict(passed=True,record='docs/development/validation/qwen-attention-chunk2048-model-preparation-r733-2026-11-05.json',sha256=sha(R/'docs/development/validation/qwen-attention-chunk2048-model-preparation-r733-2026-11-05.json'),actual_model_benchmark_complete=False)
c['optimization_status']='active_goal;R735_full256K_model_window_admitted_and_running;normalR718selected;MTPpaused'
for key in ['next','next_action','next_available_safe_action']:c[key]='Observe the same R735keeper/launcher through all8 frozen commands,collection/review/retirement/release,then external verification and exact CPU replay. Re-poll observation failures;never restart on timeout or begin another GPU scope. Publish every sample/context/order before admission.'
(E/'CURRENT.json').write_text(json.dumps(c,indent=2)+'\n')
coord=R/'docs/COORDINATION.md';s=coord.read_text();s+='\n## 2026-11-05 — R731/R732/R733 masked builds closed; R735 model scope live\n\nR731strong057073e87a8a43b108be5b78aabeecf303f830ce8157ff78ff67a9207bf9562d,\nreleased54ba68ce15a96ca28df6a58e926dfbfc14f22d10de669ffbb72ade245cb2789.\nR732strongb7a346cfe21343a72ad391fe01fac79c2aa5791839fff604784aa021555f5d49,\nrelease7c6fe2786cfcb03250bef5053762fd1d60d344eccfd2a2974625b3a65553ea87.\nR733strongaf8b624f414a4b08264d76d8da8858030fc38ce40a21a245fc5bcebac8e386d5,\nreleasefdb3472286f8a2b8f2f99340256eaff1a4afc1582bf474c9ced99da6fbd7bf69.\nAllthree original windows stay failed;608/572/797hashes and twoexternal scans\nperwindow pass. GPUmasked,zero modelforward. R733build/link/18CTests0,review1\nfrom spaced CTestcolumns;independent post-release static artifact audit passes\nwithout rebuilding. No model or device numerical object altered.\n\n';s+=f"R734stops locally before SSH with E2BIG,no remote stage/admission.\nR735run`{p['label']}`,plan`{snapshot['plan_sha256']}`\nadmitted`{ad['at']}`,supervisor{ad['supervisor_pid']}/{ad['supervisor_start_ticks']}.\nAt{snapshot['observed_at']},sameidentitylive andKFD{o['KFD']}owned;no release.\n";s+='''Same binary OFF/ON;originalQ2C1AR/noMTP PP2048/chunk2048/TG128,all128
frontiers2K..256K. Two diagnosticprofiles,two fullwarmups,fourABBAwalks.
CPU100C,900s/profile,1500s/walk,12000swhole,stopfirstfailure. Fresh registry/
boot/KFD/modelstat/storage/profiler/resources checked before stage and repeated
by keeper. Owner-waived leases=[]/ports=[];no waived operation or peer grant
claimed. Keeper owns bounded groups through review/strong closure/release;
external verification follows. No second window or futuregrant. This snapshot
is not final PP/TG,quality,retirement or release evidence.
''';coord.write_text(s)
print(json.dumps(dict(passed=True,live_checkpoint_saved=True,new_completed_benchmark_claimed=False,normal_R718_unchanged=True)))
