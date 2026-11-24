# SPDX-License-Identifier: MIT
"""Reconcile actual closed results into the existing ledger and roadmap."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=read(H/'result.json');assert r['passed']and read(H/'publication-verification.json')['passed']
lead='''## R729/R730 complete: actual GPU test of the latest attention candidate

R729 imports the exact R728 numerical objects and builds only the host/C17
qualifier:seven CTests,normal/ASan/UBSan/LSan,643build hashes and two external
scans pass. R730 then actually runs29 GPU cases:176615424bit-exact values,
nine changed-input graph replays,96timings,37artifact hashes,independent full
saved-array CPU replay and two external scans pass. All original23cases/FP64
witnesses and96timings remain;the six added full-chunk graph cases use three
FP64 witness rows each. This is GPU operator qualification,not model throughput.

| Context | Mask | Parent ms | Candidate ms | Latency change |
|---:|---|---:|---:|---:|
'''
for c in r['cells']:lead+=f"| {c['context']} | {c['mask']} | {c['native_ms']:.6f} | {c['candidate_ms']:.6f} | {c['latency_delta_percent']:+.6f}% |\n"
lead+='''
Both256K masks improve in both order strata;the128K retained-real mask loses
in both. Every sample/order/loss remains. No fitted context cutoff or static-
packet speed inference. Retain the mixed operator result for the shared-core
original-model gate;normalR718 stays selected,MTPoptimization paused.
[Complete checks,AB/BA strata and closure](ATTENTION-CHUNK2048-R730.md),
[all96event/wall samples](ATTENTION-CHUNK2048-R730-SAMPLES.csv).

'''
p=D/'LATEST-EXPERIMENT-TESTS.md';s=p.read_text();mark='## R727/R728: newer private candidate, GPU tests still open';assert s.count(mark)==1;s=s.replace(mark,lead+'## R727/R728: earlier CPU/static checkpoint, superseded by R730',1);s=s.replace('Actual GPU numerical/graph/operator/model tests for R728 are still open;','At this earlier checkpoint actual GPU numerical/graph/operator/model tests were open;').replace('GPU operator result remains R726 below;latest full model curve remains R720.','GPU operator result at that checkpoint was R726;latest full model curve remains R720.');p.write_text(s)
p=D/'README.md';s=p.read_text();old='[R727 selected phase intake](CURRENT-PHASE-COSTS-R727.md) and\n[R728 private complete-chunk implementation](ATTENTION-CHUNK2048-PREPARATION-R728.md)\nare newer CPU/static work;R728actual GPU/operator tests remain open.';new='[R728 private complete-chunk implementation](ATTENTION-CHUNK2048-PREPARATION-R728.md)\nis now GPU-qualified by [R730](ATTENTION-CHUNK2048-R730.md):29full pairs,\n176615424exact values,nine graph replays and96timings pass. Operator results\nare mixed;normalR718 stays selected pending the original-model gate.';assert old in s;s=s.replace(old,new,1).replace('operator result is [R726](HC-UP-SUBWAVE-COMPONENT-R726.md):complete GPU numerics\npass,but HC-up subwave latency+11.410540%,so it stays excluded. Earlier pending','operator result is [R730](ATTENTION-CHUNK2048-R730.md). The preceding\n[R726 HC-up test](HC-UP-SUBWAVE-COMPONENT-R726.md) regressed+11.410540%\nand stays excluded. Earlier pending');p.write_text(s)
p=D/'ATTENTION-CHUNK2048-PREPARATION-R728.md';s=p.read_text();anchor='# R728: private complete-chunk attention specialization\n';assert anchor in s;s=s.replace(anchor,anchor+'\nSubsequent [R729/R730 actual GPU qualification](ATTENTION-CHUNK2048-R730.md)\ncloses numerical/graph/operator gates with mixed timings. Original-model\nqualification remains open. The following preparation checkpoint is historical.\n',1);p.write_text(s)
p=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=p.read_text();old='- [ ] Complete R728actual GPU fixture/bit/FP64/mask/tail/image/changed-graph\n      qualification and all operator timings through256K. No speed claim yet.';new='- [x] Complete R728actual GPU fixture/bit/FP64/mask/tail/image/changed-graph\n      qualification and all operator timings through256K: R729host qualifier\n      seven CTests;R73029pairs/176615424exact values,nine graphs,96timings,\n      37hashes/full saved CPUreplay/two external scans. Mixed operator result:\n      both256K cells improve,both128K real-mask orders regress;all retained.\n      [Full matrix](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-CHUNK2048-R730.md).';assert old in s;s=s.replace(old,new,1);p.write_text(s)
p=R/'docs/PROGRESS.md';s=p.read_text();s='''## 2026-11-05 — R730 closes the latest candidate GPU test gap

R729builds only the host/C17 qualifier over both exact R728 numerical objects:
seven CTests including sanitizers,643artifact hashes/two external scans pass.
R730actually runs29full GPU comparisons/176615424bit-exact values,nine changed-
input graph replays,96event/wall samples;independent review,37artifact hashes,
complete saved-array CPU replay and two external scans pass. All original23
cases/FP64 witnesses and96timings remain;new full-chunk graphs add bounded
first/middle/last FP64 witnesses. No numerical recompilation or oracle change
to existing cases. Both256K mask/order strata improve;128K real-mask strata
regress. Every cell/sample/order stays published. Mixed candidate retained
for shared-core original-model comparison,normalR718 unchanged,MTPpaused;
no new modelPP/TG or quality claim. R728failed static gate remains failed.
[Complete measured matrix and evidence](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-CHUNK2048-R730.md).

'''+s;p.write_text(s)
p=R/'docs/COORDINATION.md';s=p.read_text();s+='\n## 2026-11-05 — R729 host qualifier and R730 actual GPU comparison closed\n\nR729plan8064939e03a3aa83979b0b265635302422f86357ce4b7ab766237a9a6f3b114a,\nstrongd338acf54021897f371ea51eb077fd8526bb9cf1b2228ec4ea4a62fa7cc8ad7e,\nrelease1a699c84fba90f33dd0b6087aff5c330d7b9bac847e029ae45ecd453f11f043f.\nGPU-masked host-only build/review/driver0;sevenCTests/643hashes/twoexternal\nscans pass. Numerical objects/images unchanged,no GPU forward in R729.\n\n';s+=f"R730run`{r['receipt']['label']}`,plan`{r['receipt']['plan_sha256']}`:\nactual GPU fixture/review/driver0,29fullpairs/176615424exact values,nine changed\ngraph replays,96timings,37hashes/full saved CPUreplay/external verification pass.\nStrong`{r['receipt']['strong_sha256']}`;release`{r['receipt']['release_sha256']}`\nat{r['receipt']['released_at']}.\n";s+='''Fresh predecessor/boot/registry/KFD/modelstat/SDK/resources checked before
stage and repeated by keeper. Two external scans verify owned PID/start/groups
absent,KFDempty,boot/model metadata and receipt/registry links unchanged.
CPU100C,900s/command,2400s window,stopfirstfailure. Owner-waived leases=[]/
ports=[];no waived-lock/port check claimed. Scans precede saved CPUreplay;
no later live scan asserted. No owned job/waiter/reservation/futuregrant remains.
No model inference,remote numerical build,install,tuning,model payload/hash/
conversion,foreign cleanup,deployment or merge. New model scope needs fresh
bounded admission. NormalR718 retained,MTPpaused;operator result mixed.
''';p.write_text(s)
# Reconcile stale presentation pointers from already published exact receipts;
# this selects no new artifact and does not rewrite old qualification data.
p=E/'CURRENT.json';c=read(p);(H/'CURRENT-before.json').write_bytes(p.read_bytes());ad=read(E/'r720-attention-tagged-normal-model256k/normal-admission.json');assert ad['passed']and ad['selected']=='R718'
for pin in ad['qualified_candidate_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
c['historical_stale_selected_fields_before_R730_ledger_reconciliation']={k:c.get(k)for k in ['selected','selected_normal_build','selected_artifacts','selected_build','normal_delivery','active_gpu_window','active_runtime']}
c.update(selected='R718 normal already selected by R720; R730 private operator candidate retained for model gate. MTP optimization paused.',selected_build=ad['selected_build'],
 selected_normal_build=dict(build_root=ad['selected_build'],binaries=ad['qualified_candidate_binaries'],admission=str((E/'r720-attention-tagged-normal-model256k/normal-admission.json').relative_to(R)),admission_sha256=sha(E/'r720-attention-tagged-normal-model256k/normal-admission.json'),normal_GPU_delivery_measured_through=262144,fresh_normal_256K_curve=True,all_context_PP_noninferiority_proven=False,all_context_AR_noninferiority_proven=False,HTTP_qualification_new=False,MTP_optimization_paused=True),
 selected_artifacts=ad['qualified_candidate_binaries'],normal_delivery=dict(status='NORMAL_PREFILL_DELIVERED',selected='R718',qualified_by='R720',fresh_contexts_through=262144,new_promotion_in_R730=False),normal_delivery_pending=None,
 latest_release=r['receipt'],latest_actual_release=r['receipt'],latest_remote_window=r['receipt'],active_gpu_window=None,active_window=None,active_runtime=None,active_CPU_completion_worker=None,owned_gpu_work_remaining=False,
 latest_actual_operator_result=dict(label='R730',passed=True,result=str((H/'result.json').relative_to(R)),result_sha256=sha(H/'result.json'),report=str((D/'ATTENTION-CHUNK2048-R730.md').relative_to(R)),decision=r['decision'],model_performance_measured=False),
 latest_actual_model_result=dict(label='R720',passed=True,normal_selected='R718',admission_sha256=sha(E/'r720-attention-tagged-normal-model256k/normal-admission.json'),report=str((D/'ATTENTION-TAGGED-NORMAL-MODEL256K-R720.md').relative_to(R))),
 latest_completed_block='R729 host qualifier and R730 actual GPU chunk specialization:29fullpairs/176615424exact values,ninegraphs,96timings,37hashes/replay/two scans. Mixed operator result retained,shared-core model gate open.',
 optimization_status='active_goal;normalR718selected;R730GPUoperator_complete_mixed;model_gate_open;MTPpaused')
for k in ['next','next_action','next_available_safe_action']:c[k]=r['next']
p.write_text(json.dumps(c,indent=2)+'\n')
source_paths=['tools/qualification/attention-chunk2048.hip','tools/qualification/attention-chunk2048-compose.py','tools/qualification/attention-chunk2048-plan.c','tools/qualification/attention-chunk2048-entry.inc','kernels/hip/qwen_flash/attention_wmma.hpp']
provenance=dict(schema='lie.numerical-port-provenance.v1',license='MIT',SPDX_License_Identifier='MIT',source_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',parent_provenance='third_party/gufo/qwen-attention-port.json',reference='Actual selected R718 tagged body from independently fetched pinned Gufo-derived attention;one compile-time parameter specialization.',source_sha256={n:sha(R/n)for n in source_paths},candidate='WmmaTaggedChunk2048Kernel',caller='Private C17 borrowed-view plan -> lie_diag_attention_chunk2048_submit;ordinary-prefill model caller not connected.',target='gfx1151/wave32',no_arithmetic_or_precision_change=True,actual_GPU_numerics=True,operator_timing=True,model_performance=False,default_enabled=False,GPU_qualification='docs/development/validation/qwen-attention-chunk2048-component-r730-2026-11-05.json',decision=r['decision'])
(R/'third_party/gufo/qwen-attention-chunk2048.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps(dict(passed=True,index_reconciled_to_closed_receipts=True,no_new_normal_promotion=True)))
