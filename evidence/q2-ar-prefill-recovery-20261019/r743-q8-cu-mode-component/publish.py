# SPDX-License-Identifier: MIT
"""Publish qualified CU-mode positive separately from its unmeasured model gate."""
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=E/'r742-q8-cu-mode-build';M=E/'r744-q8-cu-mode-model-build'
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def closed(home,planfile):
    plan=read(home/planfile);root=home/plan['label'];v=read(home/'verification.json')
    strong,release,ext=read(root/'strong-closure.json'),read(root/'release.json'),read(home/'external-check.json')
    assert v['passed']and v['external_passed']and strong['passed']and release['passed']and ext['passed']
    assert sha(root/'strong-closure.json')==release['strong_closure_sha256']==v['strong_sha256']
    assert sha(root/'release.json')==ext['release_sha256']==v['release_sha256']
    assert len(ext['scans'])==2 and all(not x['owned_pids']and not x['kfd']and not any(x['groups'].values())for x in ext['scans'])
    for name,digest in strong['artifact_hashes'].items():
        if not name.endswith('arrays.bin.gz'):assert sha(root/name)==digest,name
    return plan,root,v,strong,release
bp,br,bv,bs,brelease=closed(B,'masked-build-plan.json')
p,run,v,s,release=closed(H,'window-plan.json')
mp,mr,mv,ms,mrelease=closed(M,'masked-build-plan.json')
replay=read(H/'remote-full-array-replay.json');q=read(run/'independent-review.json')['case_results']['numerical']
assert replay['passed']and replay['artifact_hashes_verified']==s['artifact_hashes']and replay['artifact_hashes_reverified_after_replay']
assert replay['full_array_cpu_replay']['case_results']['numerical']==q
assert q['full_output_pairs']==103 and q['fp64_witnesses']==76 and q['timed_complete_arrays']==168
assert read(B/'single-mode-delta.json')['passed']
model=read(mr/'workspace/build-receipt.json')
assert model['actual_CTests']==13 and model['all38_selected_images_exact']and not model['numerical_objects_recompiled']
assert model['candidate_image_sha256']==q['loaded_codeobjects']['candidate']['expected_sha256']
table=[];rows=[];timing={}
for key,x in q['timing'].items():
    pairs=x['all_pairs'];assert len(pairs)==14 and x['measured_pairs']==x['improving_pairs']==12
    assert [t['warmup']for t in pairs]==[True,True]+[False]*12
    for pair in pairs:
        a,b=Decimal(str(pair['native_ms'])),Decimal(str(pair['candidate_ms']))
        assert pair['calls']==96 and pair['conditioning_replays']==8
        rows.append(dict(m=key,k=2560,round=pair['timing_round'],warmup=pair['warmup'],first_arm=pair['first'],
            calls=96,conditioning_replays=8,native_ms=str(a),candidate_ms=str(b),
            latency_delta_percent=str((b/a-1)*100)))
    a=sum(Decimal(str(t['native_ms']))for t in pairs[2:])/12/96
    b=sum(Decimal(str(t['candidate_ms']))for t in pairs[2:])/12/96
    delta=(b/a-1)*100
    assert abs(float(delta)-x['latency_delta_percent'])<1e-10
    assert all(t['candidate_ms']<t['native_ms']for t in pairs[2:])
    timing[key]=dict(native_us=float(a*1000),candidate_us=float(b*1000),latency_delta_percent=float(delta),
        improving_pairs=12,measured_pairs=12,order_strata=x['order_strata'])
    table.append(f"| {key} | {a*1000:.6f} | {b*1000:.6f} | {delta:.6f}% | 12/12 |")
samples=D/'Q8-CU-MODE-COMPONENT-R743-SAMPLES.csv'
with samples.open('w',newline='')as output:
    writer=csv.DictWriter(output,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
with samples.open(newline='')as source:
    saved=list(csv.DictReader(source));assert len(saved)==28
    assert sum(x['warmup']=='False'for x in saved)==24
    assert [x['native_ms']for x in saved]==[x['native_ms']for x in rows]
    assert [x['candidate_ms']for x in saved]==[x['candidate_ms']for x in rows]
qualification=dict(schema='lie.qualification.v1',experiment='R743',passed=True,GPU_used=True,
    numerical_test_passed=True,full_output_pairs=103,fp64_witnesses=76,negative_output_controls=19,
    changed_input_graph_replays=3,timed_complete_arrays=168,timing=timing,all_pairs=q['timing'],
    exact_loaded_modules=q['loaded_codeobjects'],artifact_hashes_verified=31,
    full_array_CPU_replay=True,external_retirement_passed=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    component_positive_retained=True,model_link_built=True,model_CPU_CTests=13,
    operator_performance_measured=True,model_inference=False,model_performance_measured=False,
    normal_default_changed=False,normal_selected='R718',MTP_optimization_paused=True,
    source_algorithm_and_precision_unchanged=True,future_grant=False,goal_complete=False)
validation=R/'docs/development/validation/qwen-q8-cu-mode-component-r743-2026-11-05.json'
validation.write_text(json.dumps(qualification,indent=2)+'\n')
report=D/'Q8-CU-MODE-COMPONENT-R743.md'
report.write_text('''<!-- SPDX-License-Identifier: MIT -->
# R743: unchanged Q8 CU-mode improves both complete operator shapes

All numerical GPU gates pass. The small benefit is retained:each shape improves
in all12measured pairs and both arm-order strata. This is complete isolated
Q8 operator latency,not model PP/TG. Normal R718 stays selected pending the
separate original-model gate;MTP optimization remains paused.

| Output rows M, K2560 | Native us/call | CU candidate us/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
'''+ '\n'.join(table)+'''

[All28 pairs,including four warmups and every slow sample](Q8-CU-MODE-COMPONENT-R743-SAMPLES.csv).
No gain floor,context-fitted selector or dropped sample is used.

## Measured target and one changed axis

The reused selected R720/R727 trace prices cooperative Q8 at8.849573ms/48calls,
23.7945% of one observed AR step. Actual reached shapes are36calls at
M16384/K2560 and12 atM13312/K2560. Unique logical weight bytes are2,038,824,960
per step and input2880bytes/call;these are not physical DRAM traffic or a
measured bandwidth ceiling. R741's slower two-row mapping is not retried.

This instance includes the exact native two-wave numerical body. Only the
compiler CU/WGP execution mode changes. LLVM documents that `-mcumode`
selects CU execution instead of WGP execution ([official backend guide](https://llvm.org/docs/AMDGPUUsage.html#target-features)).
No host setting,driver,clock,fan,power cap,weight format or arithmetic changes.

Actual descriptors report nativeWGP1 versus candidateCU0. Both functions use
36VGPR,11SGPR,2560LDS,zero spills/scratch,64threads,three pointer arguments
and175 instruction packets. At the barrier,the compiler changes
`s_barrier; buffer_gl0_inv` to `s_waitcnt_depctr; s_barrier`. Every other opcode
and encoded instruction word is identical. The native function is1036bytes,
candidate1032bytes;offsets after that sequence differ byfour. The first local
static reader wrongly required identical offsets;its failed assertion is
retained and the corrected full-packet reader accounts for instruction widths.
No measured occupancy or hardware-cause claim follows from this static delta.

## Actual qualification

R742compiles one isolated numerical TU for gfx1151,imports the exact R718
native object and links the complete qualifier. Eight actual CTests and
independent review pass;702hashes and two external retirement scans verify.

R743executes13numerical cases,103complete output pairs,76independent FP64
witnesses,19wrong-output controls andthree changed-input graph replays.
Five captured graphs,14nodes,nine edges and42actual pointer values validate
the unchanged native/candidate64thread,one-row geometry. Guards and encoded
operands stay intact. All168timed complete arrays match;both actual loaded
full images equal their expected bytes.

Per shape,two marked warmup pairs precede12measured pairs in alternating
orders. Each arm has equal eight graph-conditioning replays andthree distinct
weight banks,then32graph replays/96complete calls under GPU events. Copies,
archives and the numerical oracle are outside the timed interval. Full saved
CPU replay matches the frozen GPU review;all31artifact hashes are checked
before andafter replay. Raw synthetic arrays remain on.157 outside Git.

## Shared model linkage completed by R744; model execution pending

The actual bench,server andcaptured-bench clients now link the exact qualified
CU object through a private C17 ordinary-AR selector. All original model/core
archives and executor objects remain unchanged. All three clients have the
same complete fatbin:38selected images plus the exact qualified CU image.
No numerical TU is recompiled for this link.

Thirteen actual CTests pass,including ASan/UBSan/LSan. They exercise both
reached shapes,unset/OFF/ON/invalid/empty profile settings,untouched fallback
requests,borrowed arguments,once-only initialization andsticky errors. The
actual linked HIP bridge is intercepted using the actual imported8byte host
key object. Its address is required;the old stored-value mistake is explicitly
rejected. Failed residency,wrong block size andwrong LDS remain errors.

The benefit is not admitted to the normal model yet. The next gate is the
canonical original-Q2 C1AR/noMTP corpus-walk,PP2048/chunk2048/TG128 at2K/4K/
6K/8K,with two profiles,two process warmups andfull ABBA,unchanged capacity/
cache/snapshot policy,full output IDs andactual CU/native dispatch proof.
Only supported model evidence can justify automatic normal selection andthe
later256K curve. R735 remains the latest completed original-model benchmark.

- [x] One-axis source,actual ISA/descriptors and exact native control.
- [x] Full GPU arrays/FP64/guards/changed graphs/loaded images.
- [x] Both reached shapes,all timings,exact saved CPU replay andretirement.
- [x] Shared C17model linkage,13tests andthree exact client compositions.
- [ ] Actual original-model2K..8K PP2048/TG128 andwhole-model guards.
- [ ] Long-context follow-up andnormal default admission when qualified.

No owned job,waiter,reservation orfuture grant remains. Scope CPU100C,
owner-waived leases=[]/ports=[];no waived-lock reacquisition orport scan is
claimed. Two external scans check owned PID/start/groups absent,KFDempty,
unchanged boot/model metadata andexact registry/receipt links. No model hash,
conversion,install,tuning,foreign cleanup ordeployment occurs.

'''+f"R743 plan `{sha(H/'window-plan.json')}`. Strong `{v['strong_sha256']}`.\nRelease `{v['release_sha256']}` at `{release['released_at']}`.\n\nR744 model-link strong `{mv['strong_sha256']}`;release `{mv['release_sha256']}`.\n")
statepath=E/'CURRENT.json';state=read(statepath)
state.setdefault('historical_latest_release_before_R742',state['latest_release'])
latest=dict(label=mp['label'],plan_sha256=sha(M/'masked-build-plan.json'),strong_sha256=mv['strong_sha256'],
    release_sha256=mv['release_sha256'],released_at=mrelease['released_at'],passed=True,retirement_passed=True,
    actual_launch_exit=0,GPU_used=False,leases=[],ports=[],lease_policy='owner-waived-five-fds',
    external_scans=2,future_grant=False,verification=str((M/'verification.json').relative_to(R)))
state['latest_release']=state['latest_remote_window']=latest;state['owned_gpu_work_remaining']=False
state['latest_completed_block']='R742native-CU compile/eight CTests702hashes;R743full103pairs/76FP64/graphs/31hashes/exact CPU replay pass. CU improves all24pairs,latency-0.834707%/-0.684132%. R744shared C17bench/server/captured link,13CTests,all38native+exactCU images,861hashes pass. Model rates unmeasured;normalR718 selected,MTPpaused.'
state['optimization_status']='active_goal;Q8_CU_component_positive_and_shared_model_link_ready;model_gate_pending;normalR718selected;MTPpaused'
state['latest_q8_cu_mode_result']=dict(record=str(validation.relative_to(R)),report=str(report.relative_to(R)),
    component_positive_retained=True,timing=timing,actual_GPU_test=True,model_link_built=True,
    model_performance_measured=False,default_enabled=False)
state['next']=state['next_action']='Freeze and run one canonical same-binary Q8-CU model2K..8K scope using exact R744captured artifact. Reuse qualified ownership/walk gates;adapt profile target to48ordinary-AR Q8calls,not SSMprefill. Bind current R735reference prefixes and R718ON trace counts;unchanged RAM0/liveOFF/SSD0/restoreauto/PP2048/TG128/C1AR/noMTP. No numerical rebuild or gain floor;normalR718/MTPpause remain until model evidence.'
statepath.write_text(json.dumps(state,indent=2)+'\n')
(H/'publication-verification.json').write_text(json.dumps(dict(passed=True,component_hashes_verified=31,
    build_hashes_verified=702,model_link_hashes_verified=861,full_saved_replay_identical=True,
    published_pairs=28,measured_pairs=24,all_pairs_improve=True,samples_sha256=sha(samples),
    source_algorithm_and_precision_unchanged=True,normal_default_changed=False,model_rates_measured=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,timing=timing,model_link_CTests=13,model_rates_measured=False,selected='R718')))
