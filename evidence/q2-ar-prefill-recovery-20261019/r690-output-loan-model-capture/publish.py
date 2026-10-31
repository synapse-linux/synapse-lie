# SPDX-License-Identifier: MIT
"""Publish actual opaque-loan evidence without manufacturing throughput results."""
import json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
x=read(H/'result.json');assert x['passed']and x['exact_saved_CPU_replay']
assert x['decision']=='ACTUAL_MODEL_PAYLOADS_MATCH_ALIGNED_COMPONENT'
report='OUTPUT-MODEL-LOANS-R690.md';relative=str((D/report).relative_to(R))
shutil.copyfile(H/'loans.csv',D/'OUTPUT-MODEL-LOANS-R690.csv')
table='\n'.join('| '+arm['case']+' | '+str(arm['events'])+' | '+str(arm['origin_counts'][0]['payload_mod256'])+' | '+str(arm['unique_weights'])+' | '+str(arm['unique_inputs'])+' | '+str(arm['unique_outputs'])+' | '+str(arm['unique_streams'])+' |'for arm in x['arms'])
(D/report).write_text(f'''<!-- SPDX-License-Identifier: MIT -->
# R690: actual model output-projection pointer origins

All72 opaque W/X/Y/stream records from the actual model have payload residues
`[0,0,0]` modulo256. Both R685 native/full-tile arms match R688's aligned
component envelope, rather than the original guarded fixture's32/32/64 tuple.
This closes the missing runtime-origin observation for this plain-output
family. No new PP/TG, numerical/model-quality or hardware-cause claim.

| Actual model arm | Records | W/X/Y mod256 | Weight pointers | Input pointers | Output pointers | Streams |
|---|---:|---|---:|---:|---:|---:|
{table}

Each record is an opaque borrowed pointer after one original C17 API enqueue.
The observer reads no GPU value and queries no allocation base or tensor name.
Ordinals are not named-tensor identities. All records and extent checks are
published in the CSV, including full addresses. This is C1-only host metadata,
not a production concurrency contract or a fresh per-dispatch kernel trace.

## What the observation resolves

R688 changes only device allocation views, preserving all source values,
complete outputs, numerical image and event protocol. Guarded origins give
native/full-tile latency−2.507202%; aligned origins give+0.634872%, with both
replicates and both inner orders agreeing. R690 now observes the latter
tuple in all36 calls of each actual model arm.

The R683 positive remains a valid measurement of its guarded fixture; it
does not establish a gain at the model's observed origins. R685's unprofiled
model PP regression−0.173863% remains unchanged. The results match in sign,
but component events and model phases have different timing scopes: do not
equate their percentages or attribute all of R685's loss solely to alignment.
Cache/coalescing, physical DRAM bandwidth and a hardware mechanism remain
unmeasured. No old numerical output, raw sample or failure is discarded.

Future plain-output performance qualifiers must use the observed origin
envelope while retaining the guarded numerical/corner cases. This is not a
blanket alignment claim about other tensors, regimes, shapes or models.
Other families need their own source/runtime evidence. Normal R654 remains
selected; the private complete-tile model path stays OFF. No unchanged256K
retry or post-hoc context cutoff is justified.

{x['next']}

## Actual build and original-model scope

R689 compiles a bounded C17 formatter and link wrapper. The actual current
DenseF16Gemm caller invokes the wrapper exactly once, preserving the borrowed
arguments and stream; it calls the real entry once before emitting metadata.
Native failures, short/failed writes and record overflow fail the diagnostic
without another enqueue. Twelve normal/sanitizer CTests pass, including
36864 valid formatting combinations per mode, all small-capacity refusals,
native/stream forwarding and sticky failures. The independent Python reader
passes40 wrong-record controls and accepts arbitrary nonzero origins.

The initial normal observer build retains all37 normal images. A second
host-only link attaches those same observer objects to the exact R684/R685
composition, retaining all38 complete GPU images and all original archive
inputs. No numerical or executor source is rebuilt, no original binary or
provider archive is modified. This is an incremental diagnostic link, not a
new clean-product build or default delivery.

Two original-Qwen-Q2 requests, one per OFF/ON arm, use identical physical2048
IDs, C1 ordinary AR/chunk2048/TG1/cache0/noMTP, capacity262273/Yarn2 and the
existing shared-core frontend. Their sole variant delta is the existing
complete-tile OFF/ON switch; both include the same observer. All36 records
per arm, complete physical prefixes, native first token11, storage policy,
source metadata, and both selected whole-image prefixes pass. The prior R685
trace remains launch-selection evidence for the unchanged composition; no
new dispatch trace or all-module runtime census is claimed.

Logging invalidates throughput. The recorded raw bench timing fields are
diagnostic only and are not a new PP2048/TG128 benchmark, cache/concurrency/
HTTP/MTP or task-quality qualification.

## Test failures and complete retirement

R690 passes90 scope/stage/failure controls,19 whole-review mutation controls,
20 simulated fresh-state controls and both actual successful-child CPU flows.
Synthetic method fixtures are separate from the two real GPU model requests.
Two initial CPU checks exit1: an incorrect expected changed-function set and
a staged source fingerprint made stale while fixing the per-arm review call.
Their original outputs/draft/source reconstruction are retained. Regeneration
restores exact source binding and strengthens the unchanged-preflight check;
the actual successful-child tests exercise both arm-specific review calls.
All corrections precede plan freezing and GPU admission. No failed GPU attempt
or observation-timeout restart occurred in R690.

Both actual model commands, masked preflight, frozen independent reviewer
and original driver exit0. All48 artifact hashes, exact saved CPU replay and
two independent external retirement scans pass. Original driver elapsed
{x['original_driver_elapsed_s']:.3f}s; sampled CPU/GPU peaks58.375/66C under100C.
The exact registry links, unchanged boot/model metadata, empty owned PID/start/
groups and empty KFD pass. External scans precede CPU replay; no later scan or
waived-lock/port operation is claimed. Waived leases=[]/ports=[]; no owned GPU
job, lease, waiter, reservation or future grant. No remote build, install,
tuning, heavyweight model hash, conversion, foreign cleanup or deployment.

The existing independently pinned MIT Gufo numerical port and notices remain
at f783fedb9bea2ec7de941f6da4e02f4a4596b29e. New C17 observer/reader glue is
first-party MIT. Original Q8 codes/F16 scales, activations and F32 publication
are unchanged; no new quantization or precision narrowing.

Plan `{x['plan_sha256']}`.
Strong `{x['strong_sha256']}`.
Release `{x['release_sha256']}` at `{x['released_at']}`.

[All72 actual pointer records](OUTPUT-MODEL-LOANS-R690.csv).
[R688 controlled origin experiment](OUTPUT-ALLOCATION-ORIGIN-R688.md).
[R685 actual PP2048/TG128 result](OUTPUT-COMPLETE-TILE-MODEL8K-R685.md).
''')
validation=R/'docs/development/validation/qwen-output-model-loans-r690-2026-10-31.json'
validation.write_text(json.dumps(x,indent=2)+'\n')
current=read(E/'CURRENT.json')
receipt=dict(label='lie-output-loan-capture-20261031-r690',plan_sha256=x['plan_sha256'],strong_sha256=x['strong_sha256'],
 release_sha256=x['release_sha256'],released_at=x['released_at'],passed=True,actual_exit_code=0,
 artifact_hashes_verified=48,external_retirement_passed=True,exact_CPU_replay=True,leases=[],ports=[],future_grant=False,status=x['decision'])
for key in['latest_release','latest_remote_window','latest_actual_release','latest_window']:current[key]=receipt
current['latest_completed_block']='R689 bounded C17 observer/12 CTests/40 reader controls;R690 actual model OFF/ON,72 loans all W/X/Y modulo256=0,48 hashes/exact replay/two scans pass. Model-matched origins are aligned;private model remains OFF.'
current['next']=current['next_action']=x['next'];current['owned_gpu_work_remaining']=False
current['latest_local_preparation']=dict(label='R689',path=str((E/'r689-output-loan-preparation/matched-build-receipt.json').relative_to(R)),passed=True,CPU_CTests=12,GPU_used=False)
current['latest_model_origin_capture']=dict(label='R690',report=relative,events=72,payload_mod256=[0,0,0],performance_assessed=False)
current['latest_test_visibility']['model_origin_diagnostic']=relative
current['latest_result_commit_reference']='Git history for OUTPUT-MODEL-LOANS-R690.md; CURRENT cannot bind its own commit hash.'
(E/'CURRENT.json').write_text(json.dumps(current,indent=2)+'\n')
index=D/'LATEST-EXPERIMENT-TESTS.md';text=index.read_text();needle='| R688 allocation-origin GPU |'
if '| R690 actual model loan capture |'not in text:
 text=text.replace(needle,'''| R690 actual model loan capture |90 method/19 whole-review/20 fresh-state controls; two successful-child CPU flows; exact saved replay|Two original-model C1 PP2048/TG1 requests/preflight/review/driver0;72 actual loans,48 hashes/images/first outputs/two scans pass|All W/X/Y mod256=0 in both arms: actual model matches R688 aligned envelope; no new PP/TG. [All records](OUTPUT-MODEL-LOANS-R690.md)|
| R689 C17 output-loan observer |12 CPU/sanitizer CTests,40 independent reader controls; actual caller wraps once; original37/matched38 GPU images exact|Actual model observation completed by R690; preparation itself CPU/link only|No numerical rebuild, model value read or default change|
'''+needle,1)
index.write_text(text)
def prepend(path,text,marker):
 old=path.read_text()
 if marker not in old:path.write_text(text+'\n'+old)
prepend(R/'docs/PROGRESS.md',f'''## 2026-10-31 — R689/R690 actual model origin envelope verified

R689's bounded C17 link observer preserves one original enqueue/borrowed stream,
all38 numerical images and original archive inputs. Twelve CPU/sanitizer CTests,
40 independent reader controls,90 scope controls,19 whole-review mutants and20
fresh-state refusals pass; initial CPU failures remain preserved. Both actual
successful-child flows pass before freezing. No numerical/executor rebuild.

R690 completes two actual original-Q2 C1 physical2048/chunk2048/TG1/cache0
OFF/ON model requests, preflight, review and driver0. All72 actual W/X/Y loans
have modulo256=[0,0,0];36 weight pointers and one input/output/stream per arm.
Both first outputs11, prefixes/storage/selected images,48 hashes,exact saved
CPU replay and two external scans pass. This matches R688's aligned component
envelope (+0.634872% latency),not its guarded tuple (−2.507202%). No new PP/TG,
allocation-base query, quality or hardware-cause claim; R685 remains negative,
normalR654/private modelOFF unchanged. Future output qualifiers must preserve
the observed origin envelope,with guarded correctness cases separate.
{x['next']}
[All observations and limits]({relative.removeprefix('docs/')}).
''','R689/R690 actual model origin')
prepend(R/'docs/COORDINATION.md',f'''## 2026-10-31 — R690 actual output-loan FINE

Plan `{x['plan_sha256']}`. Both original-model commands,masked preflight,
frozen reviewer and driver0;72 loan records,48 hashes,exact CPU replay and two
external scans pass. Strong `{x['strong_sha256']}`;
release `{x['release_sha256']}` at `{x['released_at']}`.
Owned PID/start/groups absent,KFD empty,unchanged boot/model and exact registry
links. Scans precede CPU replay;no later scan or waived-lock/port action claimed.
Owner-waived leases=[]/ports=[];no owned job,FD,lease,waiter,reservation or future
grant. Metadata capture only,no new PP/TG or default change. New GPU scope
requires a fresh plan/live gates;no remote cleanup.
''','R690 actual output-loan FINE')
roadmap=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';text=roadmap.read_text()
needle='- [ ] Reconcile actual producer/operand/stream conditions with the isolated\n'
if '- [x] R689 bounded C17'not in text:
 text=text.replace(needle,'''- [x] R689 bounded C17 loan observer:12 CPU/sanitizer CTests,40 reader
      controls,actual single wrapped caller and all38 images/archives exact.
- [x] R690 actual model OFF/ON:72 W/X/Y/stream loans,all payloads mod256=0;
      both requests/review/driver0,48 hashes/replay/two scans pass. This closes
      the missing origin observation for this output family,not hardware cause.
      Use its observed origin envelope for future output performance probes.
'''+needle,1)
roadmap.write_text(text)
prov=R/'third_party/gufo/qwen-output-fixed.json';data=read(prov)
data['actual_model_pointer_alignment_observed']=True;data['model_pointer_origin_capture']=str(validation.relative_to(R))
data['observed_origin_scope']=dict(rows=2048,M=2560,K=6144,regime='C1 AR prefill',payload_mod256=[0,0,0],events=72,named_tensor_or_allocation_base_query=False)
prov.write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(dict(published=True,actual_model_payload_origin_observed=True,events=72,new_PP_TG=False,normal_changed=False)))
