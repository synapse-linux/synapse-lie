# SPDX-License-Identifier: MIT
"""Publish the current-route observation with its explicit performance limits."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,s):p.write_text(s)
def prepend(p,s):
    text=p.read_text();assert s not in text;write(p,s+text)
a=read(H/'analysis.json');v=read(H/'verification.json');p=read(H/'window-plan.json');root=H/p['label']
assert a['passed']and v['passed']and a['historical_comparison']['exact_counts_equal']and a['historical_comparison']['exact_state_and_maps_equal']
assert a['plan_sha256']==sha(H/'window-plan.json')and a['metadata_events']==48
for n,w in p['analysis_source_sha256'].items():assert sha(R/n)==w,n
report='IQ2-CURRENT-ROUTE-CAPTURE-R670.md'
write(D/report,f'''<!-- SPDX-License-Identifier: MIT -->
# R670: actual current-model IQ2 route capture

One actual original-Qwen-Q2 shared-core C1 physical2048/chunk2048/TG1 request
and the frozen independent review exit0. All48 count/state/map records agree
with an independent Python encoder and the original C17 replay. All34 artifact
hashes,exact saved CPU review replay and external retirement pass. This closes
R669's missing current-model observation,not a kernel speed or quality gate.

| Current PP2048 route observation | Value |
|---|---:|
| Expert/token assignments across48events | 983040 |
| Wide128 descriptors | 7023 |
| Native64 tail descriptors | 10050 |
| Useful rows in tails | 134719 (13.704325%of route assignments) |
| Mean useful rows per tail | 13.404876 |
| Tails with at most16useful rows | 7205 (71.691542%) |
| Tails with nonzero expert-row offset | 782 |
| Active experts per event | 100–429 |
| Largest expert row count | 2046 |

Every expert count,state field,map descriptor and descriptor order is also
exactly equal to the retained R347 capture for this identical first2048-token
prefix. This is a new current-binary observation,not relabelling old evidence;
it permits reuse of the historical envelope for this prefix. It does not prove
equal activations,weights,timing,all contexts or model quality. R349 already
replayed this old mixed distribution and remains negative;do not repeat that
unchanged numerical/layout instance as if its real-route gate were missing.

## Existing work and the remaining question

The descriptors nominally cover1542144rows. Current kernels already omit27717
wholly dead16-row fragments. The remaining live16fragments cover1098672rows,
of which115632are zero padding inside a live fragment. Capacity is not executed
work,GPU occupancy or physical traffic. These counts cannot support a claim
that a64-row tail always computes all64rows. Any next proposal must name a
distinct remaining delivery,reconstruction,epilogue or work-sharing reduction,
then compare complete operators on this48-map envelope. No new candidate or
source change is selected here. The2300PP/37ordinaryAR targets remain open.

## Actual path and scope

The executable is the R669 private C17 observer relink over selected normal
R654. All original objects,three normal executables and the complete numerical
GPU fatbin remain exact. Observer serialization follows the existing
counts_ready host wait;no new GPU copy,event,synchronization or numerical
kernel is introduced. Actual input IDs are the first2048physical IDs of the
retained corpus;the single output ID is11,with one prefill call and one decode
call,cache0,AR/noMTP,Yarn2/context capacity262273. No checkpoint restore/replay,
live/SSD cached tokens or new persistent row-storage copy occurs. Original
source extent metadata,FIEMAP coverage and cache inventory remain unchanged.

The complete131304-byte selected wide128 code object is observed in actual
HSA loaded storage,under two identical diagnostic roles. These roles are not
two distinct numerical modules. This does not establish a complete inventory
of every loaded model module or separately capture the native64tail module.
Complete fatbin identity is a separate local build proof,not that runtime claim.

Serialization invalidates throughput. No PP/TG rate is published from this
diagnostic. R662 remains the latest matched private model performance test;
R668 remains the latest actual complete-operator timing comparison. Normal
R654 remains selected and MTP optimization stays paused.

## Controls and closure

89scope/stage/frame/preflight/failure controls,15independent reader controls
and20fresh-state refusals pass. The genuine exit7 child is preserved. Local
null-field method-test failure and one manual masked build-info call with a
nonexistent image directory are retained;neither reached SSH/GPU/model work.
The corrected method explicitly handles null fields;the actual frozen plan
and its numerical binary are not edited after freeze. Original owned keeper
helpers/main,foreground driver and launcher are unchanged except frozen
scope/stage/preflight identities. R669's four focused sanitizer CTests remain
binding evidence;no new compilation occurred in R670.

Admitted2026-10-31T17:32:29.653165UTC,supervisor194148/start86910097;
released{a['released_at']}. Command,review and original driver exit0.
Two external scans find owned PID/start/groups absent,KFDempty,unchanged
boot/model metadata and matching registry receipts. These scans precede the
GPU-masked saved CPU replay;no extra later scan or waived-lock/port operation
is claimed. Observed command CPU/GPU peaks56.125/65C,CPUbound100C.
Owner-waived leases=[]/ports=[];no owned GPUjob,waiter,reservation or future
grant remains. No remote build/install/tuning/model hash/conversion/cleanup.

Plan `{a['plan_sha256']}`.
Strong `{a['strong_sha256']}`.
Release `{a['release_sha256']}`.

[Every current layer](IQ2-CURRENT-ROUTE-CAPTURE-R670-LAYERS.csv).
[Full current envelope](IQ2-CURRENT-ROUTE-ENVELOPE-R670.json).
[Original preparation](FIXED-PATH-ROUTE-INTAKE-R669.md).
[Current trace attribution](CURRENT-PHASE-COSTS-R663.md).
''')
write(D/'IQ2-CURRENT-ROUTE-ENVELOPE-R670.json',json.dumps(a,indent=2)+'\n')
with(D/'IQ2-CURRENT-ROUTE-CAPTURE-R670-LAYERS.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(a['layers'][0]),lineterminator='\n');w.writeheader();w.writerows(a['layers'])
receipt=dict(passed=True,scope='current original-model route metadata diagnostic only',model_performance=False,
    quality_assessed=False,normal_default_changed=False,plan_sha256=a['plan_sha256'],verification_sha256=sha(H/'verification.json'),
    analysis_path=str((H/'analysis.json').relative_to(R)),analysis_sha256=sha(H/'analysis.json'),
    report_path=str((D/report).relative_to(R)),report_sha256=sha(D/report),
    full_envelope_sha256=sha(D/'IQ2-CURRENT-ROUTE-ENVELOPE-R670.json'),
    independent_C17_and_Python=True,events=48,artifact_hashes_verified=34,
    strong_sha256=a['strong_sha256'],release_sha256=a['release_sha256'],goal_complete=False,future_grant=False)
write(R/'docs/development/validation/qwen-current-iq2-route-capture-2026-10-31.json',json.dumps(receipt,indent=2)+'\n')
link='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/'+report
rd=R/'README.md';s=rd.read_text();needle='# Synapse LIE\n\n';assert needle in s
write(rd,s.replace(needle,needle+f'''[R670 actual current-model IQ2 route capture]({link})
passes all48 independent Python/C17 map replays,34artifact hashes,actual
input/first output/loaded wide128image,unchanged direct storage and retirement.
Counts/maps equal historicalR347 for this prefix;71.691542%of tails have
at most16useful rows,but wholly dead16fragments are already skipped. This
instrumented diagnostic supplies no PP/TG;normalR654 remains selected.

''',1))
prepend(R/'docs/PROGRESS.md',f'''## 2026-10-31 — R670 current original-model route diagnostic complete

The missing R669 GPU/model observation now runs:one shared-core C1 physical
2048/chunk2048/TG1 AR request,48exact Python/original-C17 replays,34artifact
hashes,actual input/output11,complete selected wide128codeobject and unchanged
direct source/cache storage. Workload/review/driver0,exact savedCPUreplay and
two external scans pass. No numerical change or throughput/quality claim.
Every count/state/map equals historicalR347 for this prefix:7023wide/10050tail,
134719tail rows,7205tails<=16(71.691542%),782nonzero offsets. Already skipped
dead16fragments are accounted separately;do not infer occupancy from capacity.
R349 mixed-route replay remains completed negative;no unchanged retry.
89method/15reader/20fresh-state controls pass;local setup failures retained.
NormalR654selected,MTPpaused,no ownedGPUwork/futuregrant. Targets remain open.
[Actual observation and exact scope](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{report}).

''')
prepend(R/'docs/COORDINATION.md',f'''## 2026-10-31 — R670 actual current-route diagnostic FINE

Run `{p['label']}`,plan SHA256`{a['plan_sha256']}`.
Admitted17:32:29.653165UTC,supervisor194148/start86910097;released17:32:43.718085UTC.
One original-model C1PP2048/TG1 request,masked preflight,frozen review and original
driver exit0;48Python/C17 replays,34hashes and exact saved CPUreview pass.
Strong`{a['strong_sha256']}`;
release`{a['release_sha256']}`.
Two external scans:ownedPID/start/groups absent,KFDempty,boot/modelstat unchanged,
registry receipts exact. Scans precede CPUreplay;no later scan or waived-lock/
port action claimed. CPU/GPU56.125/65C,CPU100Cbound. Waivedleases=[]/ports=[];
no ownedGPUjob,waiter,reservation or futuregrant. Instrumented timing invalid,
normalR654selected,MTPpaused. No build/install/tuning/hash/conversion/cleanup.

''')
prepend(R/'docs/reference/ABI.md','''## 2026-10-31 — current-model route observer qualification

R670 executes the existing R669 private C17 wrapper without numerical change.
One C1physical2048/chunk2048/TG1 shared-core request yields48bounded metadata
records;every count/state/expert-major map agrees with independent Python and
original C17 replay. Production ABI and concurrency contracts are unchanged;
this C1 diagnostic serialization is not a thread-safe production observation
API or a performance measurement. The actual wide128codeobject is observed;
the two identical image roles are not a complete loaded-module inventory.
NormalR654andMTPstate unchanged. No new GPUcopy/event/sync or model mutation.

''')
road=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=road.read_text()
old='''- [ ] Freeze/complete one current PP2048/TG1 count/state/map diagnostic;
      independently replay all48records and bind actual input/output/images.
      Do not infer current route distribution from old R347 or report its
      instrumented duration as PP/TG. Historical R349 replay is already done.
'''
new='''- [x] R670 actual current-model PP2048/TG1 capture:all48Python/original-C17
      replays,actual input/output11,complete selected wide128image,unchanged
      storage,34hashes/exactCPUreplay/two external scans pass. Counts/state/maps
      equalR347 for this prefix;instrumented timing is invalid. Native already
      skips dead16fragments;R349 real mixed-route replay is completed negative.
'''
assert old in s;write(road,s.replace(old,new,1))
tests=D/'LATEST-EXPERIMENT-TESTS.md';s=tests.read_text()
s=s.replace('[Latest actual GPU experiment and all samples](Q8-PAIRED-TRANSPORT-COMPONENT-R668.md).',f'[Latest actual model diagnostic]({report});[latest GPU operator timings](Q8-PAIRED-TRANSPORT-COMPONENT-R668.md).',1)
needle='|---|---|---|---|\n';assert needle in s
s=s.replace(needle,needle+f'| R670 actual current-model route diagnostic |89method/15reader/20fresh-state controls,exact savedCPUreplay|One original-model PP2048/TG1 request;48Python/C17 maps,input/output11,wide128image,34hashes/two scans pass|No t/s:instrumented capture;counts/maps equalR347 for this prefix;[complete result]({report})|\n',1)
s=s.replace('No new GPU/model run;current48-map diagnostic still open','No GPU/model run at R669 itself;R670 above completes the48-map diagnostic',1);write(tests,s)
prep=D/'FIXED-PATH-ROUTE-INTAKE-R669.md';s=prep.read_text();s=s.replace('## Required next observation','## Required next observation, completed by R670',1)
s+=f'\n[R670 actual current-binary capture]({report}) now closes this observation;it does not supply throughput.\n';write(prep,s)
current=read(E/'CURRENT.json')
release=dict(label=p['label'],plan_sha256=a['plan_sha256'],strong_sha256=a['strong_sha256'],release_sha256=a['release_sha256'],
    released_at=a['released_at'],passed=True,actual_exit_code=0,artifact_hashes_verified=34,external_retirement_passed=True,
    exact_CPU_replay=True,leases=[],ports=[],future_grant=False)
current.update(latest_completed_block='R670 actual current-model C1PP2048/TG1 route observation:48independent Python/original-C17 replays,34hashes,exactCPUreplay/retirement pass.Current counts/state/maps equalR347 for same prefix.No PP/TG or numerical change.',
    latest_release=release,latest_remote_window=release,owned_gpu_work_remaining=False,runtime=None,active_runtime=None,active_gpu_window=None,
    next=a['next'],goal_achieved=False,current_goal_turn_classification='progress:R670 actual current original-model capture and exact independent replays change the evidence gap to closed;historical real-route envelope confirmed',
    r670=dict(analysis=str((H/'analysis.json').relative_to(R)),validation='docs/development/validation/qwen-current-iq2-route-capture-2026-10-31.json',passed=True,performance_assessed=False,metadata_events=48),
    current_work='Current route observation complete;next distinct material byte/work reduction remains open.NormalR654selected;MTP optimization paused.')
write(E/'CURRENT.json',json.dumps(current,indent=2)+'\n')
print(json.dumps(dict(published=True,actual_current_model_capture=True,performance_claim=False,normal_default_changed=False)))
