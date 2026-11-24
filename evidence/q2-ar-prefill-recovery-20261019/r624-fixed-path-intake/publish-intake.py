# SPDX-License-Identifier: MIT
"""Publish measured old trace costs and a distinct, unimplemented next axis."""
import csv,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
d=read(H/'intake.json');assert d['passed']and d['GPU_used']is False and d['all_prefill_rows_classified']
assert sha(H/'audit-current.py')==d['audit_source_sha256']
assert read(H/'audit-corrected-thermal/result.json')['exit_code']==0
assert read(H/'audit-distribution-thermal/result.json')['exit_code']==0
assert read(H/'audit-link-thermal/result.json')['exit_code']==1
rows=[x for x in d['families']if x['arm']=='control'];assert abs(sum(x['share_percent']for x in rows)-100)<1e-9
hc=next(x for x in d['target_resources']if 'HcDownFixedSurfaceKernel'in x['reached_name'])
moe=next(x for x in d['target_resources']if 'HcMoeHalfIssueFenceKernel'in x['reached_name'])
ops=hc['ISA']['instructions'];assert ops['global_load_b128']==24 and ops['v_add_co_u32']==ops['v_add_co_ci_u32_e64']==40
assert ops['v_wmma_f32_16x16x16_f16']==2 and ops['s_barrier']==3
assert hc['metadata']['.vgpr_count']==138 and hc['descriptor_reserved_VGPR']==248
assert moe['metadata']['.vgpr_count']==91 and moe['descriptor_reserved_VGPR']==96
for x in d['target_resources']:
 assert sha(R/x['module'])==x['module_sha256']and sha(R/x['disassembly'])==x['disassembly_sha256']
 assert x['ISA']['full_function_byte_coverage']and x['metadata']['.private_segment_fixed_size']==0
for file in ('families.csv','kernels.csv'):shutil.copyfile(H/file,D/('FIXED-PATH-INTAKE-R624-'+file.removesuffix('.csv').upper()+'.csv'))
proposal=dict(implemented=False,admitted=False,GPU_qualified=False,model_measured=False,
 target='HcDownFixedSurfaceKernel,ordinary2048row prefill,gfx1151',axis='L2 operand-address generation at unchanged16-byte load width',
 mechanism='Private raw buffer128 loads with32-bit byte offsets and original base resources,against current global128 loads;preserve original payload/representation and all ordered numerical operations.',
 shape=d['original_HC_down_shape'],frame='Four pointers,32bytes,256threads,wave32,grid5x64',
 original_operand_bytes=dict(weights=320*10240*2,input=2048*10240*2),
 invariant_policy='Existing shared C17 HC-down eligibility/span/alignment/overlap plan;no new shape or dtype admission.',
 numerical_invariants=['Original F16 W/X values','two ordered K16 FP32 chains','scale0.25 and SiLU','F32 publication before RN-half','both output stores','all existing barriers'],
 no_new_quantization=True,no_new_narrowing=True,no_global_weight_mirror=True,
 historical_negative='R497 BK128/160x64 changes remain negative;this is a different address-delivery axis,not an unchanged retry.',
 first_gates=['Reversible composition over sole native body','exact current native control ELF bytes/full metadata','bound input offsets and raw-bit payload CPU tests','full function ISA/resources/spills','actual complete-array/FP64/graph/module GPU qualification before model use'],
 expected_speedup=None,physical_bandwidth_ceiling=None,occupancy_claim=False,live_GPU_scope_untouched=True,future_grant=False)
(H/'next-axis-plan.json').write_text(json.dumps(proposal,indent=2)+'\n')
result=dict(d,next_axis=proposal,old_callsite_assertion_failure_preserved=read(H/'callsite-correction.json'),
 corrected_callsite_member='executor.cpp.o',new_numerical_build=False,local_sensor_peak_C=max(read(H/'audit-corrected-thermal/result.json')['peak_c'].values()),
 result_scope='CPU intake from hash-verified closed R622 diagnostic traces/static images;not a new model/kernel performance experiment')
receipt=R/'docs/development/validation/qwen-fixed-path-intake-r624-2026-10-30.json';receipt.write_text(json.dumps(result,indent=2)+'\n')
lines=['| Family | ms per2048 chunk | Share | Dispatches per chunk |','|---|---:|---:|---:|']
for x in rows:lines.append(f"| {x['family']} | {x['ms_per_2048_chunk']:.3f} | {x['share_percent']:.3f}% | {x['dispatches_per_chunk']:.0f} |")
text='''<!-- SPDX-License-Identifier: MIT -->
# R624: current fixed-path cost and HC operand intake

This is a CPU-only intake of closed R622 traces and the exact control
executable. No kernel is added,compiled,selected or run. R623 remains the only
active GPU scope on existing driver48992. No new performance result,hardware
ceiling or occupancy benefit is claimed;R584 stays selected and MTPpaused.

## Current measured prefill budget

The control8K diagnostic has four actual2048-token chunks. Every model prefill
row is classified by the hash-bound R606rules;the exact new SSM symbol maps to
its independently qualified native family only for aggregation.55actual kernel
names per arm are retained;unknown names fail,not become zero-cost Other.
Both arms' counts/durations and the complete union/gap/overlap/span totals match
the frozen R622review exactly. The single diagnostic decode step is excluded
from this prefill table;it is not evidence for sustained AR cost. R606 remains
the separately labelled256-step AR reference.

'''+ '\n'.join(lines)+'''

HC plus dense account for47.601% of this profiled kernel time;with routed work,
the three families account for77.026%. These stage labels describe execution,
not checkpoint bit width:non-routed work includes different original formats
and state operations. Do not call the whole fixed structure F32 or Q8.
[Every family in both arms](FIXED-PATH-INTAKE-R624-FAMILIES.csv) and
[all110arm/kernel rows](FIXED-PATH-INTAKE-R624-KERNELS.csv) remain explicit,including per-dispatch mean/p95 distributions. Complete phase
kernel/union/gap/overlap/span values are retained in the receipt;trace interval
coverage is separate from unmeasured hardware busy percent.
Instrumented milliseconds are not unprofiled PP/TG or measured DRAM traffic.

## Actual HC resource depth and caller

HC down costs88.020ms/chunk over96actual calls/chunk,0.916880ms/call.
HC MoE update costs72.330ms/chunk over46calls,1.572398ms/call. Their full ELF
functions are uniquely bound to the exact R622control executable's static
images and reached trace names;only the SSM image was actually captured by
that run. No runtime-loaded HC image capture is claimed by this intake.

| Kernel | Used VGPR | Descriptor/trace reserved VGPR | LDS bytes | Scratch | Full ELF packets |
|---|---:|---:|---:|---:|---:|
| HC down fixed surface | 138 | 248 | 50688 | 0 | 598 |
| HC MoE half issue fence | 91 | 96 | 20992 | 0 | 2947 |

Both are256thread/wave32. The decoder checks all function bytes and return
blocks,excluding alignment padding. The HC-down descriptor matches the trace's
248VGPR and50,688LDS bytes.138used does not mean138allocated or prove higher
occupancy. Do not retune allocation or infer a bandwidth limit from that gap.

The actual model archive has one unresolved call from`executor.cpp.o`to
`lie_hip_qwen_hc_down_fixed_surface`. The retained source recipe identifies
`HcMixPrepared`attention/FFN paths and shared C17 eligibility. The HIP entry
calls`lie_qwen_hc_down_fixed_surface_plan_make`,which fixes2048rows over the
common checked F16/span/alignment/non-overlap owner and launchesgrid5x64.
The kernel already has only four pointers/32kernarg bytes and caller constants
M320/K10240/T2048,64x32tile,BK256,NBUF1. Another scalar-shape wrapper would
repeat existing specialization.

The first callsite audit mistakenly expected the older SSM caller object's
name`kernels.hip.cpp.o`;it exited1. Its source/log are preserved. Correcting
that expectation to the actual`executor.cpp.o`,matching the source recipe,
passes. No model/runtime code or GPU command was changed or repeated.

## Distinct next axis,not a geometry retry

The HC-down body has24static`global_load_b128`sites and40each of
`v_add_co_u32`/`v_add_co_ci_u32_e64`:80static address-carry packets. Its two
WMMA sites and three CTA-barrier sites live inside repeated loops;these are
static sites,not dynamic instruction/barrier counts or a speedup percentage.

A concrete next hypothesis is to retain16-byte payloads and specialize only
the operand address representation to raw buffer128loads with32-bit byte
offsets. Original W is6,553,600bytes and X is41,943,040bytes for the reached
shape,both below the unsigned32bit offset range. These are operand extents,
not a measured physical-byte count or achieved bandwidth. The current SSM
raw-buffer primitive is an implementation reference for the compiler API,
not qualification of this different HC path.

Keep the exact original F16 bits,two ordered K16 FP32 chains,scale0.25,SiLU,
F32 publication then RN-half,both outputs,all barriers,geometry and borrowed
stream/error semantics. No permanent mirror,quantization or new precision.
The expected benefit is lower integer address/dependency work;its size and
any compiler resource effect are unmeasured. First require exact native control,
reversible source composition,CPUoffset/raw-bit checks and full ISA/spill audit;
then complete operator/FP64/graph/loaded-module GPU gates after R623 releases.
No kernel implementation or GPU admission is provided by this record.

R497's BK128/160x64 reuse trials remain negative(+27.227% against its selected
control,0/12faster pairs). Do not retry those unchanged variants. That result
neither qualifies nor vetoes this separate fixed-tile address-delivery axis.

'''
text+=f'''[Complete machine-readable intake and proposed gate](../../../../../development/validation/{receipt.name}).
Source R622plan:`{d['source_plan_sha256']}`.
Control binary:`{d['profiled_control_binary']['sha256']}`.
No new GPUwork,host tuning,model access/conversion or future grant.
'''
(D/'FIXED-PATH-INTAKE-R624.md').write_text(text)
c=E/'CURRENT.json';state=read(c)
assert state['active_gpu_window']['label']=='lie-ssm-lds-colour-model256k-20261030-r623'
state['r624']=dict(receipt=str(receipt.relative_to(R)),CPU_only=True,new_GPU_work=False,new_kernel=False,
 all_prefill_rows_classified=True,actual_stage_source='R622 closed diagnostic traces',
 HC_down_used_VGPR=138,HC_down_reserved_VGPR=248,HC_down_LDS=50688,next_axis_implemented=False)
state['parallel_CPU_completed_block']='R624 closed R622 prefill budget and complete HC ELF/resource/callsite intake;all rows classified,138used/248reserved HCdown and80static carry packets;new raw-buffer axis proposed only'
state['current_goal_turn_classification']='progress:R623 same live driver48992 polled;R624 measured prior-trace budget/full HC ISA/caller audit and new distinct operand-delivery plan;no concurrent GPU work'
c.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_only=True,next_axis_implemented=False,resource_audits=2,profile_rows_classified=True,active_R623_untouched=True)))
