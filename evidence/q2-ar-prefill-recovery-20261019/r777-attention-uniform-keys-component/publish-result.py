# SPDX-License-Identifier: MIT
"""Publish every GPU/operator cell without fitting a context threshold."""
import csv,hashlib,json
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json');replay=read(H/'remote-full-array-replay.json');x=read(H/'external-check.json')
review=read(root/'independent-review.json');q=review['case_results']['numerical'];driver=read(H/'actual-window-driver-result.json')
assert v['passed']and v['external_passed']and replay['passed']and x['passed']and review['passed']
assert v['artifact_hashes_verified']==37 and driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
assert replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
strong=read(root/'strong-closure.json');release=read(root/'release.json')
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==x['release_sha256']
assert all(sha(root/n)==want for n,want in strong['artifact_hashes'].items()if Path(n).name!='arrays.bin')
assert len(x['scans'])==2 and all(not a['kfd']and not a['owned_pids']and not any(a['groups'].values())for a in x['scans'])
assert q['full_output_elements']==176615424 and q['full_output_pairs']==29 and q['log']['changed_input_graph_replays']==9
rows=q['log']['timings'];assert len(rows)==96;cells=[];F=lambda x:Fraction(str(x));specs={s['index']:s for s in q['arrays']['records']}
for index in sorted({a['index']for a in rows}):
 events=[a for a in rows if a['index']==index];assert len(events)==12 and all(a['warmup']==(i<4)for i,a in enumerate(events))
 native=sum(F(a['hip_ms'])for a in events[4:]if a['arm']==4)/4;candidate=sum(F(a['hip_ms'])for a in events[4:]if a['arm']==1)/4
 pairs=[]
 for j in (4,6,8,10):
  pair=events[j:j+2];a=next(a for a in pair if a['arm']==4);b=next(a for a in pair if a['arm']==1)
  pairs.append(dict(first=pair[0]['arm'],latency_delta_percent=float((F(b['hip_ms'])/F(a['hip_ms'])-1)*100)))
 strata={name:float((sum(F(events[i]['hip_ms'])for i in bb)/sum(F(events[i]['hip_ms'])for i in aa)-1)*100)for name,aa,bb in [('AB',[4,8],[5,9]),('BA',[7,11],[6,10])]}
 s=specs[index];cells.append(dict(index=index,context=s['start']+s['rows'],mask='retained-actual-ordinal0'if index%2 else'identical',native_ms=float(native),candidate_ms=float(candidate),latency_delta_percent=float((candidate/native-1)*100),order_delta_percent=strata,pairs=pairs,improving_pairs=sum(a['latency_delta_percent']<0 for a in pairs)))
assert len(cells)==8 and any(c['latency_delta_percent']<0 and all(a<0 for a in c['order_delta_percent'].values())for c in cells)
assert any(c['latency_delta_percent']>0 for c in cells)
with(D/'ATTENTION-UNIFORM-KEYS-R777-SAMPLES.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
receipt=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,future_grant=False,leases=[],ports=[],lease_policy='owner-waived-five-fds',external_scans=2)
record=dict(passed=True,decision='RETAIN_MIXED_OPERATOR_RESULT_FOR_SHARED_CORE_MODEL_GATE',cells=cells,actual_GPU_launch_verified=True,
 full_output_pairs=29,full_output_elements=176615424,changed_input_graph_replays=9,timing_samples=96,artifact_hashes_verified=37,
 independent_exact_saved_CPU_replay=True,raw_arrays_bytes=replay['raw_arrays_bytes'],raw_arrays_collected_locally=False,
 imported_images=p['loaded_images']['numerical'],numerical_objects_recompiled_in_GPU_window=False,host_qualifier_build='R776',
 no_precision_or_FP_arithmetic_change=True,receipt=receipt,default_enabled=False,normal_model_caller_connected=False,
 selected_normal='R757',model_inference=False,model_performance_measured=False,quality_assessed=False,
 MTP_optimization_paused=True,no_fitted_context_cutoff=True,no_arbitrary_minimum_gain_floor=True,
 all_warmups_and_slow_samples_retained=True,cause_of_timing_delta_identified=False,
 next='Bind the exact qualified numerical object through the existing shared C17 ordinary-prefill owner, then canonical original-Q2 corpus-walk C1 AR PP2048/chunk2048/TG128 through256K. Retain every loss and both orders. No context threshold or default promotion from this operator test.')
(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
text='''<!-- SPDX-License-Identifier: MIT -->
# R777: actual GPU test of wave-uniform attention key metadata

The candidate passes complete exact numerical, FP64, graph, loaded-image,
saved-array CPU replay and retirement checks. Performance is mixed. The128K
saved-real mask improves0.567565% in both order strata;the identical mask at
that depth regresses0.593717%. Retain the small positives and every negative
for a shared-core original-model gate. Normal R757 stays selected;MTP stays
paused. This report measures complete operators in milliseconds,not model t/s.

| Context | Mask | Selected parent ms | Candidate ms | Latency change | AB | BA | Faster pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
'''
for c in cells:text+=f"| {c['context']} | {c['mask']} | {c['native_ms']:.6f} | {c['candidate_ms']:.6f} | {c['latency_delta_percent']:+.6f}% | {c['order_delta_percent']['AB']:+.6f}% | {c['order_delta_percent']['BA']:+.6f}% | {c['improving_pairs']}/4 |\n"
text+='''
Negative latency change means faster. Each cell is one complete2048-row
attention operation:mask compaction,K/V,QK,softmax,PV and output. Four declared
warmups precede two ABBA blocks. All96event/completed-wall samples remain in
[the CSV](ATTENTION-UNIFORM-KEYS-R777-SAMPLES.csv). No pooling across different
masks or depths,dropped slow sample,fitted cutoff or arbitrary gain floor.
The saved real masks are historical R428ordinal0 operands,not a new current
model mask histogram. Transfers,allocation,oracle and archive are outside the
operator event. These milliseconds do not establish original-model PP/TG.

## Single hypothesis and actual current control

The current R759 selected-candidate profile attributes171.435248ms per2048
chunk (11.235668%,nine calls/chunk) to tagged attention. This prior instrumented
attribution ranks the family;it is not this fixture's timing or a causal gain.
The checkpoint Q2 label does not describe this kernel's F32 query/gate,F16 KV,
F32 score/online state and WMMA output arithmetic.

The existing gather returns the same four key IDs,count and visibility flags
for every lane. The private candidate explicitly transfers those integer values
to wave-uniform scalar state using readfirstlane after each full-wave gather.
Both calls occur before conditional key loads,with every32-lane wave active.
The same shared-list barriers and immutable mask loan establish uniformity.
No lane-dependent data is broadcast,no block barrier is removed,and no list,
mask scan,K/V request,query geometry or floating-point expression changes.
This is not R728's compile-time2048/0 specialization. The candidate still takes
runtime n_tokens and first_query_group in the full ten-argument ABI. Its private
C17 qualification plan admits full2048 chunks;small/tail/last-only calls keep the
original parent. No production caller/default is changed.

The imported parent object is exactly R718 tagged attention,still present
byte-for-byte in the selected R757 bench (`be91e9f83c160e31e5843291d05f4ad7ea3fcde8ab53377a212656adfb424ada`).
Its complete image `a24d01f5a6e3815c4daf35c9a6f866a434172dd327382aef368c768d9411ee66`
is independently found exactly once in that normal executable.

| Byte-complete static property | Parent late / early | Candidate late / early |
|---|---:|---:|
| Instruction packets |6429 /6429|6441 /6440|
| Used VGPR |215 /219|210 /210|
| Used SGPR |46 /46|47 /47|
| readfirstlane packets |17 /17|29 /29|
| WMMA packets |14 /14|14 /14|
| Block barriers |7 /7|7 /7|
| LDS bytes |29744 /29744|29744 /29744|
| Scratch / spilled registers |0 /0|0 /0|

Logical operand bytes are unchanged. The extra scalar-transfer instructions and
lower used VGPR are charged facts,not proof of achieved occupancy,stalls or
physical bandwidth. No causal resource explanation is established.

## Tests actually executed

- R774actual C17/C++20 entry recording:120calls per normal/sanitized mode,
  12private and108fallback calls;27malformed views refused. Normal and
  ASan/UBSan/LSan pass,including the real C17 borrowed owner and sticky errors.
  Reversible-source controls reject eight changed sources. Fixture composition
  preserves every array and mathematical oracle AST;only graph identity checks
  change. No CPU model forward is used.
- R775fails HIP compile because the generated header needs the qualifier header
  include directory. Preserve actual failure,617verified artifacts and verified
  retirement. No GPU kernel or CTest ran in that failed build.
- R776corrects only the CMake include path. One numerical HIP translation unit,
  **10/10actual CTests**,full native/private early/late ABI and byte-complete
  function audit,normal/sanitized linked images and739hashes/retirement pass.
- R777GPU workload,frozen reviewer,driver and collector exit0. **29full output
  pairs/176615424values** compare bit-for-bit,including signed zero. Nine changed
  graph replays bind actual functions,grids,blocks and all ten arguments.
  Input immutability,guards,replay,last-group ownership and232bad-view refusals
  pass. Original FP64 witnesses remain;the six added full-chunk graph cases use
  rows0/1024/2047. Independent Python recomputes C++ witnesses within1e-11,
  preserving the1e-3absolute/relative bound. This is not original-F32 fidelity
  or task-quality qualification.
- All37artifact hashes,exact saved full-array CPU replay and two external
  retirement scans pass.36metadata/image files are collected locally;raw full
  arrays remain hash-bound on .157,outside Git.

CPU controls include61extended-log defects,16loaded-image envelope defects,
normal/sanitized legacy/tagged reader controls,source/entry and frozen transport
checks. They are separate from the actual GPU test above. Local NumPy is absent;
the planning script extracts only pure case/extent helpers by AST,does not claim
local numerical-reader execution,and uses the installed remote NumPy for both
actual complete numerical reviews. No dependency was installed.

## Decision, provenance and closure

Keep the mixed candidate for the original-model test,not as a selected default.
A context-dependent result cannot justify a cutoff fitted to these eight cells.
The existing shared C17 ordinary-prefill boundary is the next integration path;
bench and server must reach the same owner. Decode and MTP are outside this delta.
The latest model rates remain R758,normalR757 selected;2300PP/37ordinary-AR is open.

The composer adapts LIE's shared tagged attention body with Gufo MIT ancestry
pinned at`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. Preserve
`third_party/gufo-NOTICE`/`gufo-LICENSE`;source and helper tests retain MIT markers.
No sibling DS4 source,model,service or qualified evidence is changed.

'''
text+=f"Frozen plan`{receipt['plan_sha256']}`. Strong`{receipt['strong_sha256']}`;release`{receipt['release_sha256']}` at`{receipt['released_at']}`.\n"
text+='''Two external scans verify owned PID/start/groups absent,KFDempty,boot/model
metadata and registry/receipt links exact. CPU100C,bounded900scommand/2400swindow.
Owner-waived leases=[]/ports=[];no waived operation claimed. Scans precede saved
CPU replay;no later live scan implied. No owned GPUjob,installation,tuning,
foreign cleanup,deployment or future grant remains.
'''
(D/'ATTENTION-UNIFORM-KEYS-R777.md').write_text(text)
print(json.dumps(dict(passed=True,cells=len(cells),samples=len(rows),retained_small_positives=True,normal_default_changed=False,model_tps_measured=False)))
