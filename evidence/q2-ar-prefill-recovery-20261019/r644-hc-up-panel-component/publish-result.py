# SPDX-License-Identifier: MIT
"""Publish the complete closed component result without changing its scope."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');want=(H/'window-plan.sha256').read_text().strip();x=read(H/'result.json')
assert sha(H/'window-plan.json')==want==x['plan_sha256']
v=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json');external=read(H/'external-check.json')
assert all(d['passed'] for d in (x,v,replay,external))
root=H/p['label'];strong=read(root/'strong-closure.json');release=read(root/'release.json')
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==replay['artifact_hashes_verified']==36
assert len(external['scans'])==2 and all(not s['kfd'] and not s['owned_pids'] and not any(s['groups'].values()) for s in external['scans'])
assert external['model_metadata_unchanged'] and external['boot_matches'] and external['receipts_match']
assert release['future_grant'] is False and release['lease_policy']=='owner-waived-five-fds'
for name,want_hash in strong['artifact_hashes'].items():assert sha(root/name)==want_hash,name
for path,want_hash in p['source_sha256'].items():assert sha(R/path)==want_hash,path
peaks={}
for name in ('case-0-panel-up.observations.json','independent-review.observations.json'):
    for row in read(root/name):
        for key,value in row['sensors'].items():
            if '/temp' in key and key.endswith('_input') and isinstance(value,int):peaks[key]=max(peaks.get(key,value),value)
report=D/'HC-UP-PANEL-COMPONENT-R644.md';sample=D/'HC-UP-PANEL-COMPONENT-R644-SAMPLES.csv'
shutil.copyfile(H/'all-samples.csv',sample)
lines=['<!-- SPDX-License-Identifier: MIT -->','# R644: actual HC-up lossless panel GPU comparison','',
    'The one synthetic GPU fixture, independent remote review, driver and exact saved',
    'CPU replay pass. All36artifact hashes and two external retirement scans pass.',
    'The packer preserves every original16-bit payload across eight aligned bases.',
    'All121full output-array pairs are bit-identical to the actual native controls;',
    '560FP64 witnesses,38graphs and all three complete loaded images pass. Inputs',
    'are synthetic in the reached original-F16 M10240/K320 format/shape. This is',
    'operator evidence,not original-model throughput or Terminal Bench quality.','',
    'Retain the resident panel consumers for shared C17 model-owner integration.',
    'All three resident cells improve in both orders and all six pairs. Preparation',
    'is measured separately as part of each complete consumer invocation; those',
    'cells have opposite order signs. No gain from preparing a mirror on every',
    'call is established. A persistent mirror must account for preparation,actual',
    'eligible tensors,memory and lifetime before a model benchmark or default.','',
    'Normal R627 remains selected. MTP optimization remains paused. No minimum',
    'gain floor,context cutoff fitted to results,or normal admission is introduced.','',
    '## Complete operator device-event times','',
    'Rows2048 in every timed cell. Negative latency change means faster. Each',
    'sample measures32complete consumer calls after eight graph prewarm replays;',
    'three banks,two warmup pairs and six measured pairs per cell. AB/BA are',
    'the separate native-first/panel-first strata. Optional injection stays inside',
    'the complete deferred consumer; preparation scope also includes the packer.','',
    '| Consumer | Scope | Native ms | Panel ms | Change | AB | BA | Faster pairs |',
    '|---|---|---:|---:|---:|---:|---:|---:|']
for row in x['cells']:
    lines.append(f"| {row['consumer']} | {row['scope']} | {row['native_ms']:.9f} | {row['panel_ms']:.9f} | {row['latency_change_percent']:+.6f}% | {row['AB_percent']:+.6f}% | {row['BA_percent']:+.6f}% | {row['favorable_pairs']}/6 |")
lines+=['','[All96warmup/measured event samples](HC-UP-PANEL-COMPONENT-R644-SAMPLES.csv) retain',
    'every sign. Timing excludes host transfers,raw archive writing,FP64 review',
    'and CPU hash/replay work. The preparation scope is measured after the same',
    'declared warmup protocol;it is not cold-cache evidence. Subtracting its means',
    'from the resident means would not isolate packer latency or physical traffic.','',
    '## Numerical, graph and module checks','',
    '- Eight full raw pack records:26,214,400original elements,all65,536half bit',
    '  patterns and independent source/mirror/guard permutation checks. No float',
    '  arithmetic or conversion participates in packing.',
    '- 35records at96/127/128/129/2047/2048/2049rows;asymmetric,zero,subnormal',
    '  fixtures,both consumers,optional injection and six changed-input replays.',
    '- 121full output-array pairs,including16optional-injection pairs; all',
    '  publication guards and unused output arenas retain their required bytes.',
    f"- 560independent FP64 witnesses; maximum absolute error{x['FP64_max_absolute_error']:.17g}.",
    '  The frozen checker exercises one-bit and wrong-witness rejection. Exact',
    '  native/private bits are a separate gate from the FP64 tolerance.',
    '- 38graphs bind complete function,argument,dimension and dependency records.',
    '  Both combined native/private consumer images and the raw packer image',
    '  are captured in full and match the pinned embedded images.',
    '- R643 separately proves all50native full functions and resource metadata',
    '  unchanged; both private kernels retain native WMMA/barrier counts,LDS and',
    '  scratch. Static resource equality is not a measured occupancy cause.','',
    'Current evidence identifies a complete-consumer timing benefit for resident',
    'packed weights. It does not isolate cache/TLB transactions,physical bandwidth,',
    'clock effects or the cause of the order asymmetry. No rate is normalized or',
    'rescaled,and no crossing workload average is presented as model PP/TG.','',
    '## Closure and next gate','',
    f"Run`{p['label']}`,planSHA256`{want}`.",
    f"Driver elapsed{x['actual_driver_seconds']:.6f}s;fixture/review/driver exit0,no timeout.",
    f"StrongSHA256`{v['strong_sha256']}`;",
    f"releaseSHA256`{v['release_sha256']}`at`{release['released_at']}`.",
    'Two external scans find ownedPID/start/groups absent,KFDempty,unchanged',
    'boot/model metadata and the exact registry release tail. Scans precede the',
    'saved local CPU replay; no later fresh scan is claimed. Waived leases/ports',
    'remain empty: no waived operation,port availability check or future grant.','',
    f"The lossless collected archive is{x['archive']['archive_bytes']}bytes,",
    f"SHA256`{x['archive']['archive_sha256']}`. Full original bytes remain local;",
    'numerical binaries and raw archive are not added to Git. The initial CPU',
    'outer-envelope mock-role-order failure remains preserved;its correction',
    'changed no GPU qualifier,kernel,frozen reviewer or measured request.','',
    '- [x] Execute and review the complete actual GPU fixture and all samples.',
    '- [x] Collect/hash,two external retirement scans and exact frozen CPU replay.',
    '- [ ] Add shared C17 immutable-mirror ownership,actual tensor eligibility,',
    '  accounting and ordered preparation/lifetime;connect real model callers.',
    '- [ ] Build/bind bench and server over that same owner,then qualify matched',
    '  model outputs,resource fit,preparation cost and C1 PP2048/TG128 walks.',
    '- [ ] Admit any beneficial model path only after that gate. Overall P05',
    '  and the2300PP/37ordinaryAR objective remain open.','',
    '[Bound source/command/result receipt](../../../../../development/validation/qwen-hc-up-panel-component-r644-2026-10-31.json).',
    '[R643 implementation](HC-UP-PANEL-IMPLEMENTATION-R643.md).',
    '[Frozen scope](HC-UP-PANEL-COMPONENT-R644-PLAN.md).','']
report.write_text('\n'.join(lines))
proof_paths=['window-plan.json','method-draft.json','method-checks.json','freeze-checks.json','window-review-checks.json',
    'freeze-live.json','initial-readonly-lookup.json','actual-window-driver-result.json','verification.json',
    'external-check.json','independent-exact-CPU-replay.json','result.json','all-samples.csv']
receipt=dict(schema='lie.qwen.hc-up-panel-component.r644.v1',passed=True,GPU_used=True,
    model_inference=False,quality_assessed=False,operator_performance_assessed=True,model_performance_assessed=False,
    plan_sha256=want,frozen_qualifier=p['staged_sha256']['fixture'],results=x,
    source_sha256=dict(p['source_sha256']),evidence_sha256={str((H/n).relative_to(R)):sha(H/n) for n in proof_paths},
    report_sha256=sha(report),sample_csv_sha256=sha(sample),observed_temperature_maxima_mC=peaks,
    postprocessors_sha256={str((H/n).relative_to(R)):sha(H/n) for n in ['collect.py','replay.py','analyze-result.py','publish-result.py']},
    reader_was_unchanged=True,all_original_artifact_hashes_verified=True,
    resident_consumers_retained_for_model_qualification=True,model_mirror_lifetime_or_memory_fit_qualified=False,
    normal_default_changed=False,selected_normal='R627',MTP_paused=True,goal_complete=False)
receipt_path=R/'docs/development/validation/qwen-hc-up-panel-component-r644-2026-10-31.json'
receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
current_path=H.parent/'CURRENT.json';c=read(current_path)
c['previous_latest_release_before_R644']={k:c.get(k) for k in ['latest_release','latest_actual_release','latest_remote_window','latest_window']}
closed=dict(label=p['label'],plan_sha256=want,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    released_at=release['released_at'],passed=True,artifact_hashes_verified=36,external_retirement_passed=True,
    exact_CPU_replay=True,leases=[],ports=[],future_grant=False)
for key in ['latest_release','latest_actual_release','latest_remote_window','latest_window']:c[key]=dict(closed)
c['active_gpu_window']=None;c['active_runtime']=None
next_action='Implement shared C17 immutable HC-up panel mirror eligibility/lifetime/accounting and real model caller integration using R644 resident component gains. Build/bind bench and server,then matched original-model qualification including preparation/memory cost before normal admission. No new GPU window is admitted;R627selected,MTPpaused.'
for key in ['next','next_action','next_CPU_action','next_available_safe_action','next_scope_intake']:c[key]=next_action
c['latest_completed_block']='R644 actual HC-up panel GPU component:35records/121arraypairs/560FP64/38graphs/96timings,36hashes/two external scans/exact CPUreplay pass; resident gains retained,model integration pending'
c['latest_test_visibility']['latest_GPU_operator']='R644 actual HC panel:121bit-exact full array pairs,560FP64,38graphs,96samples,three complete images,36hashes/replay/closure pass'
c['latest_test_visibility']['latest_preparation']='R643 private panel implementation;actual GPU follow-up R644 now completed'
c['latest_test_visibility']['pending']=next_action
c['r643']['actual_GPU_follow_up']='R644: complete GPU numerics/operator timing/replay/closure pass; no model/default admission'
c['r644'].update(status='GPU_COMPONENT_COMPLETE_REPLAYED_CLOSED_RESIDENT_GAINS_RETAINED',GPU_started=True,
    report=str(report.relative_to(R)),receipt=str(receipt_path.relative_to(R)),receipt_sha256=sha(receipt_path),
    released=True,release=closed,actual_tests=dict(numerical_records=35,full_array_pairs=121,FP64_witnesses=560,
        graphs=38,all_samples=96,artifact_hashes=36,external_scans=2,exact_CPU_replay=True),
    performance=x['cells'],normal_default_changed=False,model_caller_connected=False)
c['previous_goal_turn_classification']={'classification':'progress','evidence':'24dd75b0b implements/compiles/host-tests and links R643 private HC panel qualifier with exact50native function preservation'}
c['current_goal_turn_classification']={'classification':'progress','evidence':'R644 actual GPU fixture/review/driver0;36hashes/external scans/exactCPUreplay. All3resident consumers improve in both orders/all6pairs;preparation scopes mixed. Next action shared C17 model integration,not another unchanged component run.'}
c['last_goal_turn']={'classification':'progress','closed':'R643 implementation committed24dd75b0b; R644 now supplies actual GPU evidence','goal_complete':False}
c['last_goal_turn_classification']='progress: actual R644 GPU numerics/operator timing and exact replay/closure complete; model integration and overall targets remain open'
current_path.write_text(json.dumps(c,indent=2,ensure_ascii=False)+'\n')
keep=R/'build/KEEP-CURRENT.json';k=read(keep)
k['qualified_private_hc_up_panel_R644']=dict(status='component_positive_resident_model_unqualified',
    label=p['label'],plan_sha256=want,receipt=str(receipt_path.relative_to(R)),release=closed,
    keep_exact_frozen_qualifier_and_images=True,normal_selected='R627',future_grant=False)
k['private_hc_up_panel_R643']['status']='actual_GPU_component_passed_R644; model integration still pending'
keep.write_text(json.dumps(k,indent=2)+'\n')
proof=dict(passed=True,GPU_run_completed=True,model_performance_assessed=False,
    six_cells_published=True,all96samples_retained=True,model_default_unchanged=True,
    receipt_sha256=sha(receipt_path),report_sha256=sha(report),samples_sha256=sha(sample),
    goal_complete=False)
(H/'publication.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)
