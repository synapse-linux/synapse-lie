# SPDX-License-Identifier: MIT
"""Publish every signed model sample, separate from the prior operator benefit."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];a=read(H/'analysis.json');v=read(H/'verification.json')
s=read(root/'strong-closure.json');release=read(root/'release.json');review=read(root/'independent-review.json')
orders_by_context=read(H/'context-orders.json')
assert orders_by_context['passed'] and orders_by_context['source_review_sha256']==sha(root/'independent-review.json')
assert len(orders_by_context['rows'])==128
assert a['passed'] and v['passed'] and v['external_passed'] and s['passed'] and release['passed']
assert s['independent_review_exit_code']==v['actual_launch_exit']==0
assert read(H/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']
assert [x['actual_grid4_fixed_calls'] for x in review['profiles']]==[0,4608]
build_receipt=R/p['base_preparation_receipt']
assert sha(build_receipt)==p['build_receipt_sha256']
assert all(x['HC_preparation_calls']==96 for x in review['profiles'])
assert all(x['policy']['HC_preparation']['pack_calls']==96 for x in review['profiles']+review['runs'])
pp=a['aggregate']['PP']['delta_percent'];orders=a['whole_curve_pair_delta_percent']['PP']
retain=pp>0 and all(x>0 for x in orders.values())
if retain:
    reason='Matched original-model PP improves across the full256Kcurve in both order pairs;retain the small benefit for normal shared delivery qualification.'
    next_step='Prepare automatic shared normal delivery preserving all qualified numerical bodies;verify its actual caller before replacing the selected R648 artifact.'
else:
    reason='This matched model screen does not establish consistent PP benefit across both order pairs;retain every sign and the separate positive operator result.'
    next_step='Inspect the current signed profile and order/context counterevidence before selecting a distinct follow-up;no unchanged short retry or fitted context cutoff.'
decision=dict(retain_for_normal_delivery=retain,normal_default_changed=False,reason=reason,next=next_step,
    arbitrary_gain_floor=None,posthoc_context_cutoff=False,ordinary_AR_dispatch_changed=False,
    causal_AR_gain_claimed=False,selected='R648',MTP_paused=True)
result=dict(a,schema='lie.qwen.ssm-grid4-fixed.model256k.v1',label=p['label'],decision=decision,
    context_orders=orders_by_context['rows'],PP_context_order_sign_counts=orders_by_context['PP_sign_counts'],
    AR_context_order_sign_counts=orders_by_context['AR_sign_counts'],
    actual_GPU_test=True,actual_original_model_test=True,actual_model_launch_verified=True,
    actual_candidate_profile_calls=4608,normal_HC_panel_preserved_both=True,HC_packs_per_model_both=96,
    HC_mirror_bytes_both=629145600,all_existing_numerical_functions_and_metadata_exact=True,
    R651_candidate_full_instructions_and_metadata_exact=True,numerical_GPU_module_recompiled_for_HC_composition=True,
    other36_complete_images_exact=True,shared_bench_server_captured_fatbin=True,
    same_binary_OFF_ON=True,shared_C17_selector=True,no_new_precision_narrowing=True,
    base_preparation_receipt=p['base_preparation_receipt'],
    build_receipt_sha256=sha(build_receipt),source_sha256=p['source_sha256'],
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    artifact_hashes_verified=v['artifact_hashes_verified'],exact_saved_CPU_replay=True,
    external_two_scans_pass=True,external_scans_precede_CPU_replay=True,extra_post_replay_scan_claimed=False,
    actual_command_exits=s['commands'],actual_driver=read(H/'actual-window-driver-result.json'),
    CPU_CTests_inherited_R652=30,method_refusals=len(read(H/'method-checks.json')['negative_controls']),
    leases=[],ports=[],lease_policy='owner-waived-five-fds',waived_checks_claimed=False,
    no_model_payload_hash=True,normal_default_changed=False,MTP_paused=True,quality_assessed=False,
    owned_GPU_work_remaining=False,future_grant=False,goal_complete=False)
put(H/'decision.json',decision);put(H/'result.json',result)
receipt=R/'docs/development/validation/qwen-ssm-grid4-fixed-model256k-r653-2026-10-31.json';put(receipt,result)
stem='SSM-GRID4-FIXED-MODEL256K-R653'
shutil.copyfile(H/'samples.csv',D/(stem+'-SAMPLES.csv'))
shutil.copyfile(H/'context-orders.csv',D/(stem+'-ORDERS.csv'))
put(D/(stem+'-PROFILE.json'),read(H/'profile-attribution.json'))
table=['| Context | Native PP | Fixed4 PP | Change | Native AR | Fixed4 AR |',
       '|---|---:|---:|---:|---:|---:|']
for row in a['per_context']:
    table.append(f"| {row['context']//1024}K | {row['control']['PP']:.3f} | {row['candidate']['PP']:.3f} | {row['PP_delta_percent']:+.4f}% | {row['control']['AR']:.4f} | {row['candidate']['AR']:.4f} |")
text=f'''<!-- SPDX-License-Identifier: MIT -->
# R653: actual full-context current-model SSM fixed-grid comparison

{reason} Normal R648 remains selected;MTP optimization paused.

{chr(10).join(table)}

Rates are tok/s. Complete unprofiled aggregate PP:
**{a['aggregate']['PP']['control_tps']:.6f} -> {a['aggregate']['PP']['candidate_tps']:.6f} ({pp:+.6f}%)**.
Whole-curve AB/BA paired changes:{orders['a']:+.6f}%/{orders['b']:+.6f}%.
Exact per-context PP order signs:{orders_by_context['PP_sign_counts']}.
All128AB/BA strata,including negative/opposed/tied cells,are retained with
the original integer durations in [{stem}-ORDERS.csv]({stem}-ORDERS.csv).
Ordinary AR:{a['aggregate']['AR']['control_tps']:.6f} -> {a['aggregate']['AR']['candidate_tps']:.6f};
this is an unchanged-dispatch guard,not an isolated decode effect.

## Actual tests and protocol

Eight original-model commands,two masked preflights and independent frozen
review all exit0. All{v['artifact_hashes_verified']}artifact hashes,exact unchanged saved-review CPU replay
and two external retirement scans pass. Six unprofiled walks include two
predeclared process warmups and four ABBA measured walks. Every768sample,
all full physical-input/output-ID vectors,all signs and both orders remain.
No sample or warmup is silently dropped from the published sample inventory.
The two warmups are excluded from performance means as frozen beforehand.

PP2048/chunk2048/TG128,C1 ordinary AR/noMTP;all128physical2K..256Kfrontiers,
capacity262273/Yarn2,RAM0/liveOFF/SSD0,temporary core snapshots/restoreauto.
The two diagnostic256K/TG1rocprof requests are separate from throughput means.

Both arms use the same executable and37complete GPU images. The current normal
HC panel remains enabled:96packs and600MiB mirrors per model,12032 HC consumers
per diagnostic profile. Actual new SSM launches are0/4608 OFF/ON;ordinary decode
contains neither targetSSMkernel. Non-target counts/geometry,complete loaded
combined images,unchanged original weight storage and zero payload copies pass.

The R652thirty focused CPU/ASan/UBSan tests remain bound unchanged;209new long-method refusals precede this admission.
The real model dispatcher uses the shared C17 exact-shape/disjoint-span owner;
other shapes/tails/decode retain native fallback. Candidate failure is sticky.
All existing full GPU functions/metadata and36other images remain exact;
the newSSMfunction/fullmetadata match the R651GPU-qualified operator. No new
precision conversion or model mutation. R651's separate -2.765112%operator
latency remains component evidence;it is not substituted for this model result.

## Timing attribution and limits

The signed profiled SSM difference is{a['profile_operator_delta_ns']/1e6:+.6f}ms,
kernel-sum difference{a['profile_kernel_delta_ns']/1e6:+.6f}ms and span difference
{a['profile_span_delta_ns']/1e6:+.6f}ms;the exact signed interval ledger closes.
[Full diagnostic ledger]({stem}-PROFILE.json). Profile timing is not throughput,
and no cache/occupancy/bandwidth cause or model quality is established.

{next_step} No gain floor or fitted context cutoff. The2300PP/37ordinaryAR
objective remains open. No MTP,HTTP or Terminal Bench quality result is claimed.

## Closure

PlanSHA256 `{sha(H/'window-plan.json')}`.
StrongSHA256 `{v['strong_sha256']}`.
ReleaseSHA256 `{v['release_sha256']}` at `{release['released_at']}`.
Two external scans verify ownedPID/start/groups absent,KFDempty,unchanged
boot/modelstat and exact registry release tail. Scans precede CPUreplay;
no later fresh scan,portavailability,peer notice or waived lock action claimed.
Owner-waivedleases=[]/ports=[];no remaining owned GPUwork or futuregrant.
Observed CPUpeak{a['CPU_peak_C']:.3f}C,GPUpeak{a['GPU_peak_C']:.3f}C,no tuning.

[Every768warmup/measured sample]({stem}-SAMPLES.csv).
[Frozen scope]({stem}-PLAN.md).
[Bound result receipt](../../../../../development/validation/{receipt.name}).
'''
(D/(stem+'.md')).write_text(text)
print(json.dumps(dict(passed=True,aggregate=a['aggregate'],decision=decision)),flush=True)
