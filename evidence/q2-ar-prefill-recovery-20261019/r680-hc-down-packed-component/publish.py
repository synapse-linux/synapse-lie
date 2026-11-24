# SPDX-License-Identifier: MIT
"""Publish actual complete-operator observations, not inferred model throughput."""
import csv,hashlib,json,statistics
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json');q=read(root/'independent-review.json');driver=read(H/'actual-window-driver-result.json')
assert v['passed']and q['passed']and driver['actual_child_exit_code']==0 and not driver['timeout']
assert read(H/'remote-full-array-replay.json')['identical_to_frozen_review']
release=read(root/'release.json');audit=read(E/'r679-hc-down-packed-preparation/ISA-audit.json')
orders=[];samples=[];comparisons=[]
for c in q['comparisons']:
 t=c['component']['timing'];pairs=t['pairs'];measured=[x for x in pairs if not x['warmup']]
 assert len(pairs)==14 and len(measured)==12 and all(x['calls']==48 for x in pairs)
 mean=lambda rows,key:sum(x[key]for x in rows)/sum(x['calls']for x in rows)
 parent,candidate=mean(measured,'parent_ms'),mean(measured,'fused_ms')
 assert abs(parent-t['parent_ms_per_call'])<1e-12 and abs(candidate-t['fused_ms_per_call'])<1e-12
 delta=(candidate/parent-1)*100;assert abs(delta-t['latency_delta_percent'])<1e-10
 order=[]
 for first in (0,1):
  subset=[x for x in measured if x['first']==first];assert len(subset)==6
  a,b=mean(subset,'parent_ms'),mean(subset,'fused_ms')
  row=dict(comparison=c['case'],order='AB'if first==0 else'BA',parent_ms=a,candidate_ms=b,latency_delta_percent=(b/a-1)*100,pairs=6)
  orders.append(row);order.append(row)
 assert t['improving_pairs']==0 and all(x['latency_delta_percent']>0 for x in order)
 comparisons.append(dict(comparison=c['case'],parent_ms=parent,candidate_ms=candidate,latency_delta_percent=delta,improving_pairs=0,measured_pairs=12,orders=order))
 for x in pairs:samples.append(dict(comparison=c['case'],round=x['timing_round'],warmup=x['warmup'],first='parent'if x['first']==0 else'candidate',calls=x['calls'],parent_ms=x['parent_ms']/x['calls'],candidate_ms=x['fused_ms']/x['calls'],latency_delta_percent=(x['fused_ms']/x['parent_ms']-1)*100))
for name,rows in [('HC-DOWN-PACKED-R680-SAMPLES.csv',samples),('HC-DOWN-PACKED-R680-ORDERS.csv',orders)]:
 with(D/name).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
sensors=[]
for f in root.glob('*.observations.json'):sensors.extend(x['sensors']for x in read(f))
peaks={name:max(x[name]for x in sensors if name in x)/1000 for name in ('k10temp/temp1_input','amdgpu/temp1_input')}
result=dict(passed=True,decision='RETAIN_NATIVE_PRIVATE_PACKED_WIDE_OFF',normal_default_changed=False,selected_normal='R654',
 actual_GPU_test=True,model_inference=False,model_PP_TG_measured=False,quality_assessed=False,MTP_optimization_paused=True,
 comparisons=comparisons,complete_array_pairs=240,private_shape_array_pairs=208,native_fallback_array_pairs=32,FP64_witnesses=432,
 timed_complete_arrays=336,actual_graphs=6,actual_graph_nodes=16,actual_explicit_arguments=64,full_loaded_images_match=True,
 artifact_hashes_verified=v['artifact_hashes_verified'],local_artifact_hashes_verified=v['local_artifact_hashes_verified'],
 exact_full_saved_CPU_replay=True,all28_pairs_preserved=True,minimum_gain_threshold=None,
 original_ggml_algorithm_and_K16_order=True,no_new_quantization_or_precision_narrowing=True,
 raw_archives_kept_remotely=True,raw_archives_collected_locally=False,
 source_operand_requests_reduced_one_third=True,physical_DRAM_traffic_or_occupancy_measured=False,
 plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
 external_two_scans_passed=True,external_scans_before_CPU_replay=True,extra_post_replay_scan_claimed=False,
 waived_leases=[],waived_ports=[],owned_GPU_work_remaining=False,future_grant=False,peaks_C=peaks,
 original_driver_exit=0,original_driver_elapsed_s=driver['elapsed_s'],
 method_controls=49,preparation_CPU_CTests=8,qualifier_CPU_CTests=4,
 actual_local_preparation_failure_preserved='R679 wrong copied build source;initial helper/log/exit1 retained,no GPU;corrected source/build and8tests pass',
 next='Do not retry this unchanged HC tile or add a model caller. Price remaining current Q8/F16 fixed paths and choose a distinct work/byte reduction. Keep wider HC family open;no measured cause or bandwidth ceiling inferred.')
(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
(R/'docs/development/validation/qwen-hc-down-packed-r680-2026-10-31.json').write_text(json.dumps(result,indent=2)+'\n')
rowtext='\n'.join(f"| {x['comparison']} | {x['parent_ms']:.9f} | {x['candidate_ms']:.9f} | +{x['latency_delta_percent']:.6f}% | 0/12 |"for x in comparisons)
restext='\n'.join(f"| {role} | {x['metadata']['.vgpr_count']} / {x['reserved_VGPR']} | {x['metadata']['.sgpr_count']} | {x['metadata']['.group_segment_fixed_size']} | 0 | {x['ISA']['instruction_packets']} |"for role,x in audit['resources'].items())
doc=f'''<!-- SPDX-License-Identifier: MIT -->
# R680: actual current-parent packed HC operator test

Complete correctness passes; both actual GPU comparisons regress in all12
measured pairs and both orders. Keep the current normal R654 kernel. The private
wide candidate stays OFF; no unchanged model benchmark or production integration.

| Reference comparison | Reference ms/operator | Packed-wide ms/operator | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
{rowtext}

Each comparison retains two warmup and12balanced measured AB/BA pairs,three
distinct original-F16 operand banks,500ms equal idle plus64three-bank conditioning
graph replays before each arm (outside events),48complete operators per event.
All28pairs remain in the CSV. Allocation,copies,oracles,graphs and archiving are
outside the GPU events. These are operator milliseconds,not original-model PP/TG.

## What was changed and what was preserved

Current M320/K10240/T2048 HC-down uses original F16 weights and activations,
scale0.25,SiLU,F32 then RN-half stores,two alternating ascending K16/F32 chains.
The selected64x32/BK256 control is function-byte/full-metadata/descriptor exact
to normal R654. A reversible5-edit composition permutes whole eight-half LDS
packets; it does not duplicate the numerical body. A packed64x32 matched control
isolates the candidate's64x64token reuse at identical BK256. Original40Kstages
and81barriers per CTA remain. The wider grid5x32 replaces5x64,halving logical
weight requests while activation requests stay unchanged:629145600to419430400
source operand bytes per operator. This is not a physical DRAM measurement.

The old R40564x64/BK128 and R497160x64/BK128 negatives remain;neither is retried.
This instance keeps BK256 through packed LDS. The actual result rejects its
concrete resource/reuse tradeoff without vetoing the HC family. No cause-specific
bank-conflict,occupancy,cache or bandwidth conclusion follows.

| Body | Used / descriptor-reserved VGPR | SGPR | LDS bytes | Scratch | Static packets |
|---|---:|---:|---:|---:|---:|
{restext}

All wave32/256threads,32-byte/four-pointer ABI;separate F32/F16 publications.
No new quantization,activation precision narrowing or model representation.
Actual runtime caller is only the private `hc-down-packed-gpu.cpp` fixture,
via `lie_qualify_hc_down_packed`; bench/server still call the selected owner.

## Actual tests and retirement

Both fixtures,masked preflights,frozen reviewer and original driver exit0.
240complete array pairs (208private2048-shape,32explicitly native fallback),
432independent FP64 witnesses,336timed arrays,six changed-input replays,six actual
graphs/16nodes/64arguments and both complete loaded images pass. Synthetic
operands are not captured model activations or task-quality qualification.
All{v['artifact_hashes_verified']}artifact hashes verify;{v['local_artifact_hashes_verified']}small artifacts are local,the two full raw archives
remain remote. GPU-masked full CPU replay exactly reproduces the unchanged
frozen review and rehashes all artifacts before/after replay.

Eight preparation CPU/sanitizer/entry/layout tests,four qualifier graph/reader
CTest groups and49method/stage/failure refusals pass. All65536raw half bit patterns
survive the actual C17 mapper;wrong graph arguments/grids,array bits,conditioning,
exit codes and archives are refused. The first local R679 helper accidentally
selected the older buffer-target build,then exited1 at the missing intended
object. Original source/log/exit are retained;corrected packed-target build and
tests pass. No failed local attempt is numerical GPU evidence.

Driver elapsed{driver['elapsed_s']:.3f}s. Sampled command CPU/GPU peaks
{peaks['k10temp/temp1_input']:.3f}/{peaks['amdgpu/temp1_input']:.3f}C,CPU100Cbound. Two independent external scans find owned
PID/start/groups absent,KFDempty,unchanged boot/modelstat and exact registry/
receipt links. Scans precede CPU replay;no later scan or waived-lock/port action
claimed. Waived leases=[]/ports=[];no owned job,lease,waiter,reservation or future
grant remains. No remote build/install/tuning/model hash/conversion/cleanup.

Provenance:included MIT ggml/GSQHalo body at
`Aristo94/GSQHalo.cpp@5fc881b114c1ea130f5df6a30a98be2f8d397de6`,
`ggml/src/ggml-cuda/mmb.cu:mmb_hcd_kernel`; original license remains in
`kernels/hip/qwen_flash/hc_down_f16.hip`. New packet addressing/qualifier glue
is first-party MIT. No external numerical library/dependency is added.

Plan `{result['plan_sha256']}`.
Strong `{result['strong_sha256']}`.
Release `{result['release_sha256']}` at`{result['released_at']}`.

[Every warmup/measured sample](HC-DOWN-PACKED-R680-SAMPLES.csv).
[Both execution-order strata](HC-DOWN-PACKED-R680-ORDERS.csv).
[Current phase/source attribution](CURRENT-PHASE-COSTS-R678.md).
[Typed validation](../../../../../development/validation/qwen-hc-down-packed-r680-2026-10-31.json).
'''
(D/'HC-DOWN-PACKED-R680.md').write_text(doc)
provenance=dict(schema='lie.qwen-hc-down-packed.v1',license='MIT',upstream=dict(repository='Aristo94/GSQHalo.cpp',commit='5fc881b114c1ea130f5df6a30a98be2f8d397de6',file='ggml/src/ggml-cuda/mmb.cu',function='mmb_hcd_kernel',license_retained_in='kernels/hip/qwen_flash/hc_down_f16.hip'),
 numerical_body='kernels/hip/qwen_flash/hc_down_f16_body.inc',private_source='tools/qualification/hc-down-packed-probe.hip',
 reversible_composer='tools/qualification/hc-down-packed-compose.py',reference_function='HcDownFixedSurfaceKernel',candidate_function='HcDownPackedWideKernel',matched_function='HcDownPackedControlKernel',
 actual_runtime_caller='tools/qualification/hc-down-packed-gpu.cpp:hc_packed_candidate',C17_binding_owner='lie_qwen_hc_down_fixed_surface_plan_make',regime='prefill',shape=dict(rows=2048,m=320,k=10240),
 original_storage='F16',no_new_precision_narrowing=True,compiled=True,launch_verified=True,numerical_GPU_qualified=True,
 operator_performance_qualified=False,model_caller_integrated=False,model_PP_TG_measured=False,selected_by_default=False,
 decision=result['decision'],validation='docs/development/validation/qwen-hc-down-packed-r680-2026-10-31.json',object=audit['object'],image=audit['image'])
(R/'third_party/gufo/qwen-hc-down-packed.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps(dict(passed=True,comparisons=comparisons,artifact_hashes=result['artifact_hashes_verified'],peaks_C=peaks,normal_R654_unchanged=True)))
