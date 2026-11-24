# SPDX-License-Identifier: MIT
"""Publish complete current-parent operator evidence without model extrapolation."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
a=read(H/'analysis.json');v=read(H/'verification.json');p=read(H/'window-plan.json');root=H/p['label']
assert a['passed']and v['passed']and v['full_array_CPU_replay']
for n,w in p['analysis_source_sha256'].items():assert sha(R/n)==w,n
report=D/'IQ2-HEADER-REUSE-COMPONENT-R673.md'
table='\n'.join('| '+n+' | '+f"{q['native_ms']:.9f} | {q['candidate_ms']:.9f} | {q['latency_delta_percent']:+.6f}% | {q['favorable_pairs']}/6 |"for n,q in a['cases'].items())
strata='\n'.join('| '+n+' | '+order+' | '+f"{s['latency_delta_percent']:+.6f}% |"for n,q in a['cases'].items()for order,s in q['execution_orders'].items())
release=read(root/'release.json');admission=read(root/'admission.json')
cpu_peak=max(v for k,v in a['observed_temperature_peak_mC'].items()if k.startswith('k10temp/'))/1000
gpu_peak=max(v for k,v in a['observed_temperature_peak_mC'].items()if k.startswith('amdgpu/'))/1000
assert a['decision']=='RETAIN_FOR_MATCHED_MODEL_QUALIFICATION'
report.write_text(f'''<!-- SPDX-License-Identifier: MIT -->
# R673: current IQ2 header reuse improves the complete mixed operator

Both synthetic gather distributions improve in their means and both execution
orders. Retain the exact numerical object for a matched original-model test;
normal R654 remains selected. No minimum gain threshold is applied. This is a
small measured operator result, not a model PP/TG or task-quality result.

| Gather | Native ms | Header reuse ms | Latency change | Faster measured pairs |
|---|---:|---:|---:|---:|
{table}

| Gather | Execution order | Latency change |
|---|---|---:|
{strata}

Every one of the 16 pairs is retained: four declared warmup pairs and twelve
measured AB/BA pairs. One measured pair is unfavorable. Ranges and all signed
samples are available below; means are not confidence intervals. Overlapping
timings are retained and no cause-specific occupancy/cache/bandwidth result is
inferred. The observed benefit is retained despite its small magnitude.

Each arm times three complete passes over 48 separate encoded-weight/output
banks, with two equal full-pass conditioning calls and the same wide-before-
tail order. This is eager stream-synchronized complete-operator wall time,
including its original C17 boundary. Archive/copies/oracles/graph construction
are outside the interval. It is not a graph-only event microbenchmark or a
conversion from kernel milliseconds into model t/s.
Observed command CPU/GPU peaks are {cpu_peak:.3f}/{gpu_peak:.3f} C, under the
frozen CPU 100 C bound. No clock, power, driver or host tuning is performed.

## Actual correctness and binding

Both fixtures and the frozen independent review exit0. All 870 complete array
pairs, 3264 original-IQ2 FP64 witnesses, guards, nonpadded tails and required
stores pass. Two actual graphs retain 384 nodes, 382 edges and 4608 explicit
argument values, with six changed-input replays and 42 invalid-binding refusals.
All three complete actually loaded images match their frozen expected bytes.
Full saved GPU-masked CPU replay reproduces the unchanged frozen review;
all {a['artifact_hashes_verified']} artifact hashes are verified before/after replay.

R672 links the exact saved R671 candidate and the actual selected R654 wide128
and native64 objects without numerical recompilation. The header's raw F16
bits are reused over four BK2 stages; widening, original scale products/rounding,
ordered WMMA/F32 accumulation, SwiGLU and all native64 tails remain unchanged.
No weight mirror, new format, quantization or precision conversion is added.
The current control has exact selected instruction bytes and full metadata.

The 48 count/state/maps are verified by the new R670 current-model capture.
The operands here are synthetic. They are not captured model activations or a
quality evaluation. The historical generic scale-reuse model regression remains
valid for its old instance; this current 128-feature compact-prefetch result
does not erase it or establish a whole-model benefit.

## Closure and remaining gate

One masked preflight, two fixtures, frozen review and original driver exit0.
The two raw gzip archives stay on .157 and are rehashed and fully replayed
there, GPU-masked; metadata and loaded images are collected locally. No local
raw-array copy is claimed. Two external scans find owned PID/start/groups
absent, KFD empty, unchanged boot/model metadata and exact registry links.
These scans precede CPU replay; no extra later scan or waived-port/lock action
is claimed. Owner-waived leases=[]/ports=[]; no owned GPU work, lease, waiter,
reservation or future grant remains. No original-model inference, remote
build/install/tuning/conversion/model hash/cleanup occurred in this scope.

Admitted {admission['at']}, supervisor {admission['supervisor_pid']}/start
{admission['supervisor_start_ticks']}; released {release['released_at']}.
Plan `{a['plan_sha256']}`.
Strong `{a['strong_sha256']}`.
Release `{a['release_sha256']}`.

Next, connect this exact qualified object to the shared C17 model owner for
bench/server/captured clients, preserving all unsupported phase/shape/format
fallbacks. Then run the canonical C1 AR PP2048/TG128 corpus-walk comparison,
matched inputs/cache/process lifetime and all signed warmup/measured samples.
Keep model-wide preparation, numerical-image residency, actual launches,
output/unchanged-path guards and model timings separate. Do not select a
production default or infer an end-to-end gain from these operator numbers.
MTP optimization remains paused; the 2300 PP / 37 ordinary-AR goal remains open.

[All warmup and measured pairs](IQ2-HEADER-REUSE-COMPONENT-R673-SAMPLES.csv).
[Exact qualifier construction](IQ2-HEADER-REUSE-QUALIFIER-R672.md).
[Source, static resources and historical counterevidence](IQ2-FEATURE-HEADER-REUSE-PREPARATION-R671.md).
''')
(D/'IQ2-HEADER-REUSE-COMPONENT-R673-SAMPLES.csv').write_bytes((H/'samples.csv').read_bytes())
qualification=dict(passed=True,GPU_operator_qualified=True,model_performance_assessed=False,quality_assessed=False,
    normal_default_changed=False,decision=a['decision'],cases={n:{k:v for k,v in q.items()if k!='all_samples'}for n,q in a['cases'].items()},
    full_array_pairs=870,encoded_FP64_witnesses=3264,artifact_hashes_verified=a['artifact_hashes_verified'],
    exact_CPU_replay=True,external_retirement_passed=True,plan_sha256=a['plan_sha256'],
    strong_sha256=a['strong_sha256'],release_sha256=a['release_sha256'],analysis_path=str((H/'analysis.json').relative_to(R)),
    analysis_sha256=sha(H/'analysis.json'),report_path=str(report.relative_to(R)),report_sha256=sha(report),
    full_arrays_retained_remote=True,goal_complete=False,future_grant=False)
write(R/'docs/development/validation/qwen-iq2-header-reuse-component-2026-10-31.json',qualification)
prov=R/'third_party/gufo/qwen-iq2-feature-header-reuse.json';d=read(prov)
d.update(GPU_numerical_qualified=True,performance_qualified=True,performance_scope='Synthetic complete mixed-route operator only;model pending',
    default_selected=False,model_caller_connected=False,qualification='docs/development/validation/qwen-iq2-header-reuse-component-2026-10-31.json')
write(prov,d)
link='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/'+report.name
rd=R/'README.md';s=rd.read_text();needle='# Synapse LIE\n\n';s=s.replace(needle,needle+f'''[R673 actual current-IQ2 header-reuse GPU result]({link})
passes 870 complete output pairs / 3264 FP64 witnesses, actual graphs and
three loaded images, all {a['artifact_hashes_verified']} hashes and exact saved CPU replay. Complete
mixed-operator latency improves **0.274772% / 0.215294%**, with both order means
favorable and all samples retained. Keep for a matched model comparison;
normal R654 remains selected. These milliseconds are not new model PP/TG.

''',1);rd.write_text(s)
pr=R/'docs/PROGRESS.md';pr.write_text(f'''## 2026-10-31 — R673 current IQ2 header reuse GPU qualified

Both current-parent mixed-route gathers pass arrays/FP64/graphs/refusals and
actual full loaded images. All870pairs/3264witnesses/{a['artifact_hashes_verified']}hashes/exactCPUreplay and
two external scans pass; workload/review/driver0. Complete operator latency
-0.274772%/-0.215294%, both order means favorable,11/12 measured pairs faster.
All16pairs/warmups retained. Keep this exact object for shared-model admission;
no gain floor, normal promotion, PP/TG or task-quality claim. Historical generic
scale-reuse model regression remains separate. NormalR654selected,MTPpaused,
no ownedGPUwork/futuregrant. Broader targets remain open.
[Actual results and every sample](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{report.name}).

'''+pr.read_text())
coord=R/'docs/COORDINATION.md';coord.write_text(f'''## 2026-10-31 — R673 actual IQ2 header-reuse FINE

Run `{p['label']}`,plan SHA256`{a['plan_sha256']}`.
Admitted{admission['at']},supervisor{admission['supervisor_pid']}/start{admission['supervisor_start_ticks']};
released{release['released_at']}. Masked preflight,two fixtures,frozen review
and driver0;870array pairs/3264FP64/{a['artifact_hashes_verified']}hashes/exact saved CPUreplay pass.
Strong`{a['strong_sha256']}`;
release`{a['release_sha256']}`.
Two external scans find ownedPID/start/groups absent,KFDempty,boot/modelstat
unchanged and registry receipts exact. Scans precede CPUreplay;no later scan or
waived-lock/port action claimed. Waivedleases=[]/ports=[];no ownedGPUjob,lease,
waiter,reservation or futuregrant. No model inference/build/install/tuning/
hash/conversion/cleanup. New model scope still requires fresh frozen/live gates.

'''+coord.read_text())
abi=R/'docs/reference/ABI.md';abi.write_text('''## 2026-10-31 — IQ2 header lifetime actual GPU qualification

R673 verifies the unchanged original-format header lifetime on GPU:870full
array pairs,3264FP64,two graphs/384nodes/4608arguments,42refusals and actual
three complete images. Private same-feature protocol is explicit;normal model
ABI/selection remain unchanged. Keep exact object for later shared C17 model
delivery,not a production admission or model-quality result. All numerical
objects are reused without recompilation. No new lossy conversion or copy.

'''+abi.read_text())
road=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=road.read_text();old='''- [ ] Qualify this exact R671 object in the complete same-feature mixed-route
      GPU fixture before model timing or normal selection. Arrays/FP64/guards,
      graphs/arguments/images, unchanged tails and both-order timings required.
''';new=f'''- [x] R673 actual GPU qualification:870full pairs/3264FP64/384nodes/4608args,
      42refusals/three complete images/{a['artifact_hashes_verified']}hashes/exactCPUreplay/two scans.
      Complete mixed operator -0.274772%/-0.215294%,both orders favorable,
      11/12 measured pairs faster;retain all16pairs and old counterevidence.
- [ ] Connect the exact qualified R671 object through the shared C17 model
      owner,then canonical C1 AR PP2048/TG128 corpus-walk comparison and
      supported full-context/default admission. No operator-to-model prediction.
''';assert old in s;road.write_text(s.replace(old,new,1))
tests=D/'LATEST-EXPERIMENT-TESTS.md';s=tests.read_text();needle='|---|---|---|---|\n';assert needle in s
s=s.replace(needle,needle+f'| R673 current IQ2 header reuse |Nine qualifier CTests,70method/20fresh-state controls,exact savedCPUreplay|Two gathers/review/driver0;870pairs/3264FP64/graphs/images/{a["artifact_hashes_verified"]}hashes/two scans pass|Operator -0.274772%/-0.215294%,both orders favorable;model gate open;[all results]({report.name})|\n',1)
s=s.replace('[latest GPU operator timings](Q8-PAIRED-TRANSPORT-COMPONENT-R668.md)','[latest GPU operator timings](IQ2-HEADER-REUSE-COMPONENT-R673.md)',1)
s=s.replace('Not yet run; no GPU scope frozen','R673 above completes the actual operator gate',1);tests.write_text(s)
for name in ['IQ2-FEATURE-HEADER-REUSE-PREPARATION-R671.md','IQ2-HEADER-REUSE-QUALIFIER-R672.md']:
    f=D/name;f.write_text(f.read_text()+f'\n[R673 actual GPU qualification]({report.name}) now closes the separate operator gate;model/default admission is still pending.\n')
for name,report_name in [('qwen-iq2-feature-header-reuse-preparation-2026-10-31.json','IQ2-FEATURE-HEADER-REUSE-PREPARATION-R671.md'),('qwen-iq2-header-reuse-qualifier-2026-10-31.json','IQ2-HEADER-REUSE-QUALIFIER-R672.md')]:
    f=R/'docs/development/validation'/name;q=read(f);q['report_sha256']=sha(D/report_name);write(f,q)
c=read(E/'CURRENT.json');release_state=dict(label=p['label'],plan_sha256=a['plan_sha256'],strong_sha256=a['strong_sha256'],
    release_sha256=a['release_sha256'],released_at=a['released_at'],passed=True,actual_exit_code=0,artifact_hashes_verified=a['artifact_hashes_verified'],
    external_retirement_passed=True,exact_CPU_replay=True,leases=[],ports=[],future_grant=False)
c.update(latest_completed_block='R672 exact-object qualifier and R673 actual GPU header-reuse qualification complete:870pairs/3264FP64/graphs/images/hashes/replay/retirement pass.Small complete-operator benefit in both gathers/orders retained for model gate.',
    latest_release=release_state,latest_remote_window=release_state,owned_gpu_work_remaining=False,runtime=None,active_runtime=None,active_gpu_window=None,
    current_goal_turn_classification='progress:R672 actual qualifier and R673 complete GPU arrays/graphs/operator timing/retirement/replay;positive instance retained',
    current_work='R673 positive component retained;shared C17 model caller and canonical PP2048/TG128 comparison remain next.NormalR654selected,MTPpaused.',
    next='Connect the exact qualified R671 header-reuse object through shared C17 model ownership for bench/server/captured,then matched canonical C1 AR PP2048/TG128 comparison before default admission.No recompile or unchanged negative retry.',
    r672=dict(passed=True,CPU_only=True,GPU_used=False,validation='docs/development/validation/qwen-iq2-header-reuse-qualifier-2026-10-31.json'),
    r673=dict(passed=True,GPU_operator_qualified=True,model_PP_TG_pending=True,normal_default_changed=False,decision=a['decision'],
        validation='docs/development/validation/qwen-iq2-header-reuse-component-2026-10-31.json'),goal_achieved=False)
c['r671'].update(GPU_numerical_qualification_pending=False,GPU_qualified_by='R673',model_PP_TG_pending=True)
write(E/'CURRENT.json',c)
print(json.dumps(dict(published=True,actual_GPU_operator_qualified=True,decision=a['decision'],model_performance_assessed=False,normal_default_changed=False)))
