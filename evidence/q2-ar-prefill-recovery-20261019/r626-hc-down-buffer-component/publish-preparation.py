# SPDX-License-Identifier: MIT
"""Record executable qualifier readiness without claiming it has run on GPU."""
import datetime
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
b=read(H/'build-result.json');method=read(H/'method-checks.json')
freeze=read(H/'freeze-checks.json');outer=read(H/'window-review-checks.json');plan=read(H/'method-draft.json')
assert b['passed'] and method['passed'] and freeze['passed'] and outer['passed']
assert plan['method_only_draft'] and not (H/'window-plan.json').exists()
assert method['plan_sha256']==freeze['plan_sha256']==sha(H/'method-draft.json')
for file,want in plan['source_sha256'].items():assert sha(R/file)==want,file
for file,path in plan['local_inputs'].items():assert sha(R/path)==plan['staged_sha256'][file],file
for name in ('build-thermal','method-thermal','freeze-tests-thermal','window-review-tests-thermal'):
    x=read(H/name/'result.json');assert x['exit_code']==x['child_exit_code']==0 and x['reason'] is None
receipt=dict(schema='lie.qwen.hc-down-buffer-qualifier-preparation.v1',
    status='LOCAL_QUALIFIER_READY_GPU_NOT_ADMITTED',CPU_only=True,actual_GPU_execution=False,
    full_GPU_numerics_qualified=False,performance_measured=False,model_inference=False,
    numerical_object_rebuilt=False,CPU_CTests=4,build=b,
    method_checks=dict(negative_controls=len(method['negative_controls']),
        unchanged_owned_helpers=method['unchanged_owned_helpers'],actual_nonzero_exit_preserved=True),
    freeze_checks=freeze,outer_inner_reader_checks=outer,
    inner_CPU_reader=dict(complete_synthetic_array_pairs=120,synthetic_FP64_witnesses=216,
        deliberately_wrong_array_rejections=36,graph_and_protocol_rejections=97,
        old_inner_schema_omission_reproduced_and_corrected=True),
    source_protocol_composition=dict(reversible_edits=2,unchanged_numerical_oracle_functions=6,
        unchanged_timing_conditions=True,missing_duplicate_or_repeated_transform_refusals=8),
    planned_GPU_operation_contract=plan['operation_contract'],
    draft_plan_sha256=sha(H/'method-draft.json'),pending_predecessor=plan['predecessor_pending'],
    owner_waived_leases=[],owner_waived_ports=[],future_grant=False,
    selected='R584',MTP_paused=True,normal_default_changed=False)
path=R/'docs/development/validation/qwen-hc-down-buffer-qualifier-preparation-r626-2026-10-30.json'
path.write_text(json.dumps(receipt,indent=2)+'\n')
report='''<!-- SPDX-License-Identifier: MIT -->
# R626: complete HC operand-buffer qualifier prepared, GPU pending

**The executable and CPU review gates pass. No R626 GPU command has run.**
This prepares R625's unchanged numerical object for a single complete operator
comparison. R623 remains the only admitted GPU scope; R584 selected, MTP paused.

## What is complete locally

- Both numerical objects are linked without rebuilding them. The R625 native
  control and raw-buffer candidate whole images/function bytes are present
  exactly. Both generic fallback function bodies and complete metadata match
  the current R622 control image; their runtime capture is not claimed.
- The fixture reuses the complete retained HC numerical/timing body. One
  reversible include edit binds the new four-pointer graph observer. One
  schema-classification edit enables the new reader protocol; six numerical
  oracle functions remain AST-identical and all timing conditions stay exact.
- Four CTests pass: normal and ASan/UBSan actual graph ABI tests, reversible
  fixture/reader composition, and the real inner full-array reader. Each graph
  test rejects46 bad bindings. Eight composition controls reject changed or
  ambiguous anchors. The full CPU reader consumes120 synthetic array pairs,
  checks216 FP64 witnesses and rejects36 deliberate array corruptions plus97
  graph/protocol faults. It reproduces the original reader's missing-schema
  refusal; the new positive test reaches the actual inner array loop.
- The actual outer reviewer also consumes that complete CPU fixture and
  rejects eight wrong-hash, failed/timed-out child, changed expected-load
  storage, wrong capture extent/status and altered-reader controls. CPU image
  copies intentionally simulate capture records only to test the checker;
  they are not evidence that a GPU module loaded or a kernel ran.
- The owned lifecycle method passes47 rejecting controls, staged archive
  round-trip and actual preserved exit7. Eighteen freeze controls pass,
  including refusal of the actual uncollected R623 predecessor. The complete
  current model predecessor closure gate is retained. A draft cannot admit.

All local work uses masked GPU visibility, nice10, at most two compiler jobs
and a98C CPU ceiling. Observed peakCPU94.625C. These are CPU/tooling tests,
not model serving, GPU numerical equivalence, achieved occupancy or speed.

## Planned single GPU scope

Exactly one synthetic fixture, with no model inference or payload hash. M320,
K10240, private2048rows, original F16 operands,64x32/BK256/NBUF1,256threads,
both F32 and RN-half outputs and the same ordered math. Other tested rows
exercise the shared native fallback and remain labelled separately.

Require120 complete array pairs,104 selected-shape and16 native-fallback,
216 independent FP64 witnesses, guards and immutable inputs, three graph
replays with changed inputs, eight explicit graph nodes/32arguments/five edges,
and exact actually loaded parent/candidate module storage. Both functions
share one audited module but must have distinct symbols and the four-pointer
ABI. Timing requires14 retained pairs(two warmup plus12 measured), both order
strata, three distinct banks,48 calls per event, equal500ms idle and192
conditioning calls per arm outside events. All168 timed output arrays are
checked. No minimum gain cutoff or discarded slow sample.

The bounded draft is300s per fixture/1200s whole/CPU100C. Freeze/admission
must follow R623's verified review, strong closure, release, two external
scans and exact CPU replay, then fresh registry/boot/KFD/model-stat/CPU/RAM/disk
checks. Owner-waived leases=[] and ports=[]; no waived check is claimed.
Collection, independent full-array replay and owned retirement/release checks
remain part of the scope. No new GPU admission, reservation or future grant
is provided by this preparation; no build/install/tuning/conversion/cleanup.

[Machine-readable readiness and planned contract](../../../../../development/validation/qwen-hc-down-buffer-qualifier-preparation-r626-2026-10-30.json).

- [Actual build, four CTests and masked preflight exits](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/commands.json).
- [Real inner-reader test log, exact bytes](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/CTest.log.raw.json).
- [47 method refusals and preserved child failure](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/method-checks.json).
- [Freeze refusal checks](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/freeze-checks.json).
- [Actual outer/inner CPU review checks](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/window-review-checks.json).
'''
(D/'HC-DOWN-BUFFER-QUALIFIER-R626.md').write_text(report)
index=D/'LATEST-EXPERIMENT-TESTS.md';text=index.read_text()
anchor='| R625 HC-down operand-buffer preparation |'
row=next(line for line in text.splitlines() if line.startswith(anchor))
text=text.replace(row,row+'\n| R626 complete HC-buffer qualifier | Four CPU/sanitizer/reader CTests,47method refusals,18freeze controls and actual outer/inner CPU review pass;no GPU run | No numerical GPU or performance result | Executable ready;pending R623 verified release and fresh admission |',1)
index.write_text(text)
progress=R/'docs/PROGRESS.md'
entry='''## 2026-10-30 — R626 complete HC-buffer qualifier locally ready

R625 numerical objects are linked unchanged into one complete HC qualifier.
All actual native/candidate images/functions and both current R622generic
fallback bodies/metadata remain exact. One fixture graph-include edit and one
reader schema-classification edit preserve all six numeric oracles and timing
conditions. Four CPU CTests pass: graph normal/sanitizer, composition and the
real complete inner array reader. It consumes120synthetic pairs/216FP64 and
rejects36array defects/97protocol controls, including reproduction of the old
inner schema omission. The actual outer/inner CPU review additionally rejects
eight hash/exit/timeout/simulated-capture/reader faults. No CPU image copy is
claimed as a runtime GPUcapture.

47method refusals/archive staging/preserved exit7 and18freeze controls pass.
The pending R623predecessor cannot admit. Local masked build/review peakCPU
94.625C below98C. Draft scope:one300s fixture,1200s whole,CPU100C;full arrays,
FP64,changed graphs,exact loaded module,both-order complete-operator timing,
collection/replay,strong closure/release/two external scans. Owner-waived FD/
port checks are not claimed. No R626GPUwork,model run or measured gain yet.
R623 remains sole live scope;R584selected,MTPpaused.

[Executable readiness, actual tests and complete open GPU contract](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-BUFFER-QUALIFIER-R626.md).

'''
progress.write_text(entry+progress.read_text())
readme=R/'README.md';text=readme.read_text();intro='''The [R626 complete HC-buffer qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-BUFFER-QUALIFIER-R626.md)
is built from the unchanged numerical objects. Four CPU/sanitizer/reader tests,
owned-method refusals and real outer/inner review checks pass. The original
schema-omission failure is reproduced by a real reader test. No R626 GPU run,
loaded-module capture or speed result is claimed; R623 remains the active scope.

'''
text=text.replace('The [R625 private HC-down operand variant]',intro+'The [R625 private HC-down operand variant]',1);readme.write_text(text)
state=read(E/'CURRENT.json');assert state['active_runtime']['driver_session_id']=='48992'
assert state['latest_release']['label'].endswith('r622')
observation=max((E/'r623-ssm-lds-colour-model256k').glob('frontier-observation-*.json'))
live=json.loads(read(observation)['stdout']);assert live['supervisor_alive'] and live['release'] is None
state['r626']=dict(status=receipt['status'],receipt=str(path.relative_to(R)),
    report=str((D/'HC-DOWN-BUFFER-QUALIFIER-R626.md').relative_to(R)),
    method_draft_sha256=receipt['draft_plan_sha256'],actual_GPU_execution=False,new_GPU_scope_admitted=False,
    pending_predecessor=receipt['pending_predecessor'])
state['r623']['latest_verified_frontier_observation']=dict(path=str(observation.relative_to(R)),
    sha256=sha(observation),current_case=live['current_case'],last_completed_model_point=live['last_completed_model_point'],
    completed_cases=live['completed_cases'],supervisor_alive=True,observation_is_not_performance_qualification=True)
state['parallel_CPU_completed_block']='R626 complete HC-down raw-buffer qualifier locally ready;4CTests,47method/18freeze/8outer-review controls pass. GPU qualification pending R623 verified release.'
state['next_CPU_action']='Finish collection/exact replay and all128context results for the sole live R623. Then freeze one R626 complete-operator scope against its verified release and fresh live state;no numerical object rebuild.'
state['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(E/'CURRENT.json').write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(published=True,local_qualifier_ready=True,actual_GPU_execution=False,
    active_R623_case=live['current_case'],selected='R584',MTP_paused=True)))
