# SPDX-License-Identifier: MIT
"""Publish CPU/static preparation distinctly from the ongoing GPU scope."""
import datetime,hashlib,json,re
from pathlib import Path
R=Path.cwd();H=R/'evidence/q2-ar-prefill-recovery-20261019/r614-ssm-input-buffer-preparation'
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(Path(p).relative_to(R)),sha256=sha(p))
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
a=read(H/'ISA-audit-final.json');g=read(H/'guard-tests-final.json');b=read(H/'build-result.json')
assert a['passed'] and g['passed'] and b['passed'] and b['actual_device_and_CPU_helpers_shared']
assert a['object']==b['object'] and sha(R/b['object']['path'])==b['object']['sha256']
assert sha(R/a['candidate_image']['path'])==a['candidate_image']['sha256']
assert all(sha(R/p)==digest for p,digest in a['source_sha256'].items())
thermals={k:read(H/(k+'-thermal/result.json'))for k in ('build','final-build','final-audit','final-guards')}
assert all(v['exit_code']==v['child_exit_code']==0 for v in thermals.values())
assert all(max(v['peak_c'].values())<98 for v in thermals.values())
plan_path=R/'evidence/q2-ar-prefill-recovery-20261019/r612-ssm-tap-cache-model256k/window-plan.json'
plan=read(plan_path)
unchanged={k:dict(count=len(plan[k]),all_exact=all(sha(R/p)==v for p,v in plan[k].items()))
           for k in ('source_sha256','analysis_source_sha256')}
assert all(v['all_exact']for v in unchanged.values())
obs_path=sorted(plan_path.parent.glob('observation-*.json'))[-1]
obs=read(obs_path);assert obs['actual_exit_code']==0
runtime=json.loads(obs['stdout'])
assert runtime['plan_sha256']==sha(plan_path)
commands=[x for x in runtime['progress']if x['event']=='case_complete']
assert [x['case']for x in commands]==plan['cases'][:len(commands)]
assert all(x['actual_exit_code']==0 for x in commands)
assert runtime['release']is None and runtime['current_case']=='control-a'
record=dict(schema=1,scope='R614 private SSM original F16 input buffer-address preparation',
    passed=True,GPU_used=False,numerical_GPU_qualified=False,performance_assessed=False,
    model_caller_integrated=False,normal_default_changed=False,selected='R584',MTP_paused=True,
    hypothesis=a['hypothesis'],object=b['object'],candidate_image=a['candidate_image'],
    parent_image=a['parent_image'],canonical_projection=a['legacy_preprocessor_paths'],
    CPU_CTests=5,CPU_contracts=a['CPU_tests'],ASan_UBSan_LSan=True,
    wrong_HIP_envelopes_refused=4,invalid_HIP_actual_exits=[x['actual_exit_code']for x in g['real_HIP_instantiation_refusals']],
    native_GPU_functions_unchanged=25,full_native_metadata_unchanged=True,kernarg_bytes=160,
    resources={role:dict(used_VGPR=v['metadata']['.vgpr_count'],reserved_VGPR=v['reserved_VGPR'],
        SGPR=v['metadata']['.sgpr_count'],LDS=v['metadata']['.group_segment_fixed_size'],
        scratch=v['metadata']['.private_segment_fixed_size'],static_packets=v['ISA']['instruction_packets'],
        operations={op:v['ISA']['instructions'].get(op,0)for op in
        ('buffer_load_b128','global_load_b128','buffer_load_u16','s_barrier')})
        for role,v in a['resources'].items() if role in ('parent','candidate')},
    source_sha256=a['source_sha256'],instruction_payload_bytes=a['per2048chunk_bytes'],
    source_provenance=dict(license='MIT',canonical_body='kernels/hip/qwen_flash/f16_projection_body.inc',
        official_Gufo_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
        source_owner='Single canonical projection body; generated private two-edit include exists only in build directory',
        parent='Selected R584 buffer-mode2 native SSM as saved in R606; R609 coefficient reuse is not enabled here'),
    actual_device_and_CPU_coordinate_helpers_shared=True,
    GPU_input_coherence_and_graph_replay_unqualified=True,
    local_CPU_peak_C=max(max(v['peak_c'].values())for v in thermals.values()),
    evidence={k:bind(H/v)for k,v in dict(build='build-result.json',audit='ISA-audit-final.json',
        guards='guard-tests-final.json',CTest='final-CTest.log',commands='final-build-commands.json',
        shared_coordinates='share-coordinate-helpers.json').items()},
    thermal_evidence={k:bind(H/(k+'-thermal/result.json'))for k in thermals},
    R612_frozen_sources=unchanged,R612_observation=bind(obs_path),
    R612_plan=bind(plan_path),R612_completed_commands=[x['case']for x in commands],
    R612_current_case=runtime['current_case'],
    pending=['Complete and strongly close existing R612 long GPU comparison, collect/hash/exact saved CPU review and publish all samples',
        'Link the immutable R614 numerical object into the complete SSM qualifier',
        'Freeze and run separate full-array/FP64/history/tail/changed-input and coefficient/graph/loaded-image GPU gates',
        'Measure complete-operator time with both orders before any model or normal-default admission'],
    future_grant=False)
receipt=R/'docs/development/validation/qwen-ssm-input-buffer-preparation-2026-10-30.json'
write(receipt,record)
(D/'SSM-INPUT-BUFFER-PREPARATION-R614.md').write_text('''<!-- SPDX-License-Identifier: MIT -->
# SSM input-address preparation R614: CPU/static only

No R614 GPU run or throughput result exists yet. This private candidate changes
only address delivery of the original F16 activation vectors: native flat64bit
pointers become typed buffer resources with32bit offsets. Selected original-Q8
weight delivery stays buffer-mode2. BM256/BN128/BK2, eight wave32 groups,
prefetch, LDS, ordered WMMA/F32 arithmetic, convolution, history and tails stay.
No precision conversion, new global memory, repacking or default is introduced.
R584 remains selected; MTP stays paused.

The canonical `f16_projection_body.inc` is unchanged. A fail-closed build-time
composer makes two bounded edits into a private generated include. Reversing
the edits recovers the exact canonical bytes; three missing/ambiguous/changed
anchor controls refuse. CPU and GPU code share the actual coordinate helpers,
which are checked independently against original64bit reference coordinates.
There is no second maintained numerical body. The original25 GPU functions
and their complete metadata remain exact in the26-function module.

Five focused CTests pass, including normal and ASan/UBSan/LSan entry and layout
checks. Per mode:128 valid entry bindings,6400 pre-enqueue refusals,256 sticky
failure checks;6062080 vector coordinates,5918720 live vectors with exact
single ownership,143360 masked tail vectors and440 invalid-coordinate refusals.
Twelve arguments/160byte ABI and the unchanged convolution boundary entry are
checked. Four actual wrong-HIP instantiations fail their intended guards.
Local GPU visibility is masked; CPU peak80.750 C is below98 C.

| Full function/resource fact | Parent | Candidate |
|---|---:|---:|
| Metadata used VGPR | 211 | 210 |
| Descriptor reserved VGPR | 248 | 248 |
| SGPR | 23 | 26 |
| LDS bytes | 49152 | 49152 |
| Scratch bytes | 0 | 0 |
| Static instruction packets | 3868 | 3865 |
| Buffer128bit load sites | 8 | 16 |
| Global128bit load sites | 136 | 128 |
| WMMA instructions | 64 | 64 |
| CTA barriers | 2 | 2 |

These are complete-object ISA facts, not GPU speed or measured occupancy.
Activation instruction payload remains671088640 bytes per2048-token chunk;
Q8 weight instruction payload remains713031680 bytes. Neither is a measured
DRAM count. F16 input values are already present in the selected baseline;
this candidate does not convert F32 input to F16.

Final numerical object SHA256:
`d82f1e3f9a64d899daf4ecf5f9bc5e3585b7eddaf1fbbeb1c5020832dee10606`.
Final complete image SHA256:
`0e754a5c28f8cc0af860032b0d55433a76d4ea8f34cc88fdad6a5a18fef93c5a`.
Initial build/audit evidence remains separately retained; final gates bind the
shared-helper rebuild and its fresh complete-image audit.

GPU input-refresh/coherence, full arrays, FP64 witnesses, history/tails, changed
input/coefficient graph replays, actual loaded module and complete-operator
timing remain required. They have not passed by compiling this code. R612 is
still the sole admitted GPU scope; its frozen sources remain exact. Finish and
release it before any new GPU qualification. No R614 model caller is connected.

[Hash-bound preparation receipt](../../../../../development/validation/qwen-ssm-input-buffer-preparation-2026-10-30.json).
[Latest actual experiments and test gaps](LATEST-EXPERIMENT-TESTS.md).
''')
(D/'LATEST-EXPERIMENT-TESTS.md').write_text('''<!-- SPDX-License-Identifier: MIT -->
# Latest Qwen SSM experiments: actual tests and open gates

Snapshot 2026-10-30, R612 observation `'''+obs_path.stem.removeprefix('observation-')+'''`.
"CPU/static" does not mean a GPU experiment was run. PP/AR rates below come
only from unprofiled original-model corpus-walks. Operator milliseconds measure
the complete isolated GPU operator and cannot be read as model tok/s.

| Item | Actual GPU test | Performance result | Status |
|---|---|---|---|
| R608 current-buffer128x128 tile | Full arrays/FP64/tails/history/changed graphs pass | 4.833446 to8.710265 ms, +80.208% latency | Slower, private OFF |
| R610 original F32 coefficient reuse | Full arrays/FP64/tails/history/changed coefficients and activations/loaded image pass | 4.801884 to4.776092 ms, -0.537135% latency;5/6 pairs improve | Small component benefit retained |
| R611 same candidate, original model2K–8K | Two diagnostic profiles, two warmups, four ABBA walks all exit0 | PP1604.473649 to1604.533526 (+0.003732%);AR27.734148 to27.732671 (-0.005326%) | Opposite order signs; broad model gain not established |
| R612 same candidate, original model2K–256K | Both profiles and both full warmups exit0;control-a is running | Four measured full walks not yet complete | Active; no final long result |
| R613 argument/operand intake | No GPU run; no new kernel introduced | No performance claim | Eight CPU decoder negatives and full-object static audit pass |
| R614 F16 activation buffer addressing | Not run on GPU | No performance claim | Five CPU/sanitizer tests and four HIP compile-time refusals pass; GPU numerical/timing gates pending |

R611 unprofiled rates, C1 AR/noMTP, PP2048/chunk2048/TG128, cache off:

| Context | Control PP tok/s | Candidate PP tok/s | Control AR tok/s | Candidate AR tok/s |
|---|---:|---:|---:|---:|
| 2K | 1699.227 | 1700.283 | 27.70525 | 27.72283 |
| 4K | 1591.483 | 1591.916 | 27.73490 | 27.71787 |
| 6K | 1568.528 | 1569.775 | 27.75897 | 27.75673 |
| 8K | 1565.825 | 1563.498 | 27.73752 | 27.73330 |

R611 has148 verified collected hashes, exact saved CPU replay and two external
retirement scans. All outputs/reference IDs and actual candidate dispatch
checks pass. This is not a task-quality claim. All samples/order counterevidence
are in [R611's full report](SSM-TAP-CACHE-MODEL8K-R611.md) and its linked CSV.
[R610 component report](SSM-Q8-TAP-CACHE-COMPONENT-R610.md) retains the complete
operator evidence. [R614 CPU/static preparation](SSM-INPUT-BUFFER-PREPARATION-R614.md)
explicitly lists its open GPU gates.

R612's one live driver remains23745 under frozen plan
`c36156587bc037c327f5647b308b760793eb0bf54656691302dfc597bfc47e86`.
Complete the four measured full-context walks, collect and hash the artifacts,
replay the unchanged reviewer and verify strong closure/release/external scans
before publishing final R612 rates. No concurrent GPU run or restart is added.
The numerical object for R614 is prepared for a later separate qualification;
it has no GPU result or model/default admission. R584 remains selected and
MTP remains paused.
''')
current_path=R/'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json';current=read(current_path)
current['r614']=dict(receipt=str(receipt.relative_to(R)),CPU_static_preparation_passed=True,
    GPU_used=False,numerical_GPU_qualified=False,performance_assessed=False,
    model_caller_integrated=False,normal_default_changed=False)
current['latest_completed_block']='R614 private input-address CPU/static preparation; GPU numerical and performance gates pending'
current['latest_test_visibility']=dict(report=str((D/'LATEST-EXPERIMENT-TESTS.md').relative_to(R)),
    observation=bind(obs_path),R612_completed_commands=[x['case']for x in commands],
    R612_current_case=runtime['current_case'],R614_GPU_test_pending=True)
write(current_path,current)
print(json.dumps(dict(receipt=str(receipt.relative_to(R)),report=str((D/'LATEST-EXPERIMENT-TESTS.md').relative_to(R)),
    GPU_used=False,R612_current_case=runtime['current_case'])))
