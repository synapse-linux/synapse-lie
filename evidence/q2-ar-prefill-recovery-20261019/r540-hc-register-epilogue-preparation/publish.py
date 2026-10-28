# SPDX-License-Identifier: MIT
"""Publish only proven source/CPU/static preparation, preserving first failure."""
from pathlib import Path
import hashlib,json,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2]
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def put(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
isa=read(H/'ISA-proof.json');cpu=read(H/'CPU-proof.json')
assert isa['passed']and cpu['passed']
assert read(H/'build-run/result.json')['exit_code']==1
assert 'undefined reference to `lie_qwen_hc_plan_make\'' in(H/'build-CPU.log').read_text()
assert read(H/'CPU-run/result.json')['exit_code']==read(H/'audit-run/result.json')['exit_code']==0
for mode in ['normal','sanitized']:
 assert read(H/f'CPU-map-{mode}.json')==dict(passed=True,CPU_only=True,full_output_indices=5242880,chain_stream_provenance_checks=41943040,bad_mapping_refusals=4,GPU_used=False)
 assert read(H/f'CPU-binding-{mode}.json')==dict(passed=True,CPU_only=True,refusals=8245,tile_bijection=640,GPU_used=False)
for obj in isa['objects'].values():assert sha(R/obj['path'])==obj['sha256']
selected={p:sha(R/p)for p in ['build/q2-hc-moe-normal-candidate-r509/synapse-lie-bench','build/q2-hc-moe-normal-candidate-r509/synapse-lie-server','build/q2-hc-moe-normal-candidate-r509/synapse-lie-bench-captured']}
assert list(selected.values())==['667b95208d14900faf0103b84d53ec442a2357dc7f1b5bf66887aa14b77bdebd','37c8e4a3b251e3521f91c12804b4be507e1606328e040def1cc6829c5b519dd0','b7cc8bf8303d2abf0ab1e2a2e906c3c2d9c45f9d80e956e0eafc532f655b3a8f']
sources=['kernels/hip/qwen_flash/hc_deferred.hpp','kernels/hip/qwen_flash/hc_mix_deferred_body.inc','kernels/hip/qwen_flash/hc_register_epilogue.inc','kernels/hip/qwen_flash/hc_register_epilogue_map.h','tools/qualification/hc-register-epilogue-probe.h','tools/qualification/hc-register-epilogue-probe.hip','tools/qualification/test-hc-register-epilogue-map.c','tools/qualification/hc_register_epilogue/CMakeLists.txt']
sourcepins={p:sha(R/p)for p in sources}
resources={k:dict(symbol=x['symbol'],module=x['module'],module_sha256=x['module_sha256'],function_sha256=x['ISA']['code_sha256'],VGPR=x['metadata']['.vgpr_count'],SGPR=x['metadata']['.sgpr_count'],LDS_bytes=x['metadata']['.group_segment_fixed_size'],scratch_bytes=x['metadata']['.private_segment_fixed_size'],VGPR_spills=x['metadata']['.vgpr_spill_count'],SGPR_spills=x['metadata']['.sgpr_spill_count'],explicit_args=x['explicit_args'],kernarg_bytes=x['metadata']['.kernarg_segment_size'],static_instruction_packets=x['ISA']['instruction_packets'],static_barrier_packets=x['ISA']['instructions'].get('s_barrier',0),static_WMMA_packets=sum(v for n,v in x['ISA']['instructions'].items()if n.startswith('v_wmma_')))for k,x in isa['rows'].items()}
assert all(x['scratch_bytes']==x['VGPR_spills']==x['SGPR_spills']==0 for x in resources.values())
report='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-EPILOGUE-PREPARATION-R540.md'
(R/report).write_text('''<!-- SPDX-License-Identifier: MIT -->
# HC deferred mix: retain low-chain registers — R540

Status: private source/CPU/static preparation complete; GPU numerical and
performance qualification pending. R509, its R520 full256K curve and the MTP
pause remain unchanged. No new inference, throughput or quality claim.

## Paid target and distinct mechanism

The retained R508 first2048-token diagnostic attributes 305.265933ms to HC
(24.975% of1222.283691ms). The actual deferred mixer owns46calls/40.796161ms;
this3.34% share is the target, not the whole HC family. Native entry
`lie_hip_qwen_hc_mix_deferred` uses original F16 weights M10240/K320, 2048rows,
null Q8 publication, and16x40 CTAs of512threads. Its neighboring48call normalized
Q8-view branch is distinct and is not changed. No new GPU profile was run.

Keep the low K16 chain in its original wave registers. Only the high chain
publishes gates to the existing padded LDS planes. Low-chain waves exchange
their two half-wave gate streams with wave32 shuffles, then compute the same
rounded low+high F32 sum, ordered four-stream F32 FMAs and original F32/F16
publications. Every lane executes its shuffle before choosing the writer.
The stage-entry/end matrix barriers remain; two epilogue barriers publish high
and retire all readers. Tail token predicates remain. The private borrowed-span
binding admits only the existing full2048/no-Q8 envelope, so this is not generic
shape or normalized-Q8-view qualification.

This differs from R204/R436: those publish both chains into separate doubled
LDS arenas and use the common consumer. R436 current-view latency regressed
0.2866%,3/6 favorable; it remains negative. R530 only narrowed the ABI; R533
retiled BM128. Neither axis is repeated here. No donor build, foreign source,
model conversion, quantization or precision reduction is introduced.

## Costs and tradeoffs

| Static field | Selected native | Register epilogue |
|---|---:|---:|
| VGPR |242|250|
| SGPR |33|30|
| LDS bytes |24576|24576|
| Scratch / spills |0|0|
| Explicit arguments |11|11|
| Kernarg bytes |344|344|
| Full-function packets |3817|6883|
| Static barrier packets |26|18|
| Static WMMA packets |16|16|

Source-level gate requests per CTA fall from524288 to262144bytes and source
CTA barriers44to36. These are logical requests, not measured physical traffic.
GEMM geometry, K16 chains and accumulation work are unchanged. The epilogue uses
half as many active writer lanes, doing more work per lane; new shuffles and
higher register/static instruction counts are material costs. Reduced LDS
requests/barriers alone do not establish faster execution or occupancy.
No measured bandwidth ceiling is available for this operator.

## Invariant and CPU checks

The exact R509 numerical compiler/options produce a native control and one
private candidate locally with GPU visibility masked, nice10 and sequential
HIP compiles. All24original full function bodies and metadata, and20public host
entry bodies are byte-identical in both objects. Full11argument layout and
workgroup ABI remain. Removing only the private preprocessor branches restores
the previous shared body exactly. Whole-function ISA extraction checks every
encoded byte, including all return blocks, and excludes padding. Two invalid
global private selections refuse compilation.

Four CTests pass: integer output provenance and native borrowed-span admission,
each normal and ASan/UBSan/LSan outside sandbox. The map covers5242880destinations,
41943040chain/stream identities and four deliberate mapping defects. Binding
checks retain8245refusals and640tile bijection. These are CPU integer/ownership
checks, not numerical inference or GPU parity.

The first CPU link exited1 because the new target omitted existing C17
`qwen_hc.c`/`qwen_token_ops.c`. Preserve that failure, add the two existing owner
sources, then complete the four tests without recompiling either HIP object.
Peak local CPU82.375C under98C. No remote command, model read or GPU use occurred.

## Remaining acceptance

Build the rejecting complete-array/FP64 fixture over this exact numerical
object. Bind actual full11argument graphs, loaded image, distinct poisons,
changed inputs and unsupported-Q8 refusals. Keep the isolated mixer test separate
from complete producer/down/mix/injection chain qualification. Measure balanced
AB/BA complete-chain latency and retain every warm/slow pair. A useful result
still needs the shared bench/server caller and matched original-model
PP2048/TG128 through256K with ordinary-AR guards before any default admission.
Approximately2300PP/37AR remains open; broader P05 is not closed.
''')
peak=max(max(read(H/p)['peak_c'].values())for p in ['build-run/result.json','CPU-run/result.json','audit-run/result.json'])
receipt=dict(schema='synapse-lie.hc-register-epilogue-preparation.v1',date='2026-10-28',passed=True,status='PRIVATE_SOURCE_CPU_ISA_COMPLETE_GPU_UNQUALIFIED',parent_commit=read(H/'hypothesis.json')['parent_commit'],shape=read(H/'hypothesis.json')['shape'],resources=resources,source_sha256=sourcepins,objects=isa['objects'],native_full_functions_metadata_exact=24,public_native_host_bodies_exact=20,original_body_restored_byte_exact=True,full11argument_ABI_layout_exact=True,CPU_tests=4,ASan_UBSan_LSan_passed=True,CPU_output_indices=5242880,CPU_chain_stream_provenance_checks=41943040,bad_mapping_refusals=4,CPU_binding_refusals=8245,expected_compile_refusals=2,first_CPU_link_exit=1,first_CPU_link_failure_retained=True,numerical_objects_unchanged_after_link_fix=True,local_peak_CPU_C=peak,logical_request_budget=read(H/'hypothesis.json')['logical_request_budget'],evidence_root=str(H.relative_to(R)),report=report,report_sha256=sha(R/report),selected_artifacts_sha256_unchanged=selected,GPU_used=False,GPU_numerics_qualified=False,operator_performance_assessed=False,model_inference=False,normal_default_changed=False,new_precision_conversion=False,new_quantization=False,MTP_resumed=False,physical_DRAM_traffic_measured=False,occupancy_measured=False,future_grant=False)
receipt['evidence_sha256']={str(p.relative_to(H)):sha(p)for p in sorted(H.rglob('*'))if p.is_file()and p.name!='preparation-receipt.json'and '__pycache__'not in p.parts}
record='docs/development/validation/qwen-hc-register-epilogue-preparation-2026-10-28.json';put(R/record,receipt)
provenance={'SPDX-License-Identifier':'MIT','upstream':'https://github.com/gufo-org/gufo','pin':'f783fedb9bea2ec7de941f6da4e02f4a4596b29e','notice':'third_party/gufo-NOTICE','parent_provenance':'third_party/gufo/qwen-hc-deferred-surface.json','reference_function':'lie::qwen_hip::hc::HcMixDeferredNormKernel','candidate_function':'lie::qwen_hip::hc::HcMixRegisterEpilogueKernel','actual_runtime_caller':'Private lie_qualify_hc_register_epilogue only;no model selection','adaptation':'Retain low K16 chain in registers;publish only high chain in existing LDS;preserve original rounding and full11ABI','source_sha256':sourcepins,'qualification_record':record,'qualification_record_sha256':sha(R/record),'GPU_qualified':False,'performance_assessed':False,'default_enabled':False}
put(R/'third_party/gufo/qwen-hc-register-epilogue.json',provenance)
state_path=H.parent/'CURRENT.json';state=read(state_path)
state['previous_goal_turn_classification']='no progress:status-only recap;revalidated clean b4c93e5c8 and took next available HC source/CPU/ISA action'
state['last_goal_turn']={'classification':'progress','block':'R540 distinct selected deferred-HC register epilogue source/CPU/ISA preparation','receipt':record}
state['latest_completed_block']='R540 private HC register epilogue source/CPU/ISA preparation;GPU parity and complete-chain timing pending'
state['last_completed_block']=state['latest_completed_block']
state['current_work']='R540 prepared;R509/native unchanged. Build exact-object rejecting full-array/FP64 and complete producer/down/mix/injection qualifier before GPU admission.'
state['next']=state['next_action']='R541 exact-object HC register-epilogue qualifier:actual full11argument graphs,original arrays/FP64,complete producer/down/mix/injection timing. No unchanged R436/R530/R533 retry;MTPpaused.'
state['hc_register_epilogue_preparation']={'receipt':record,'sha256':sha(R/record),'evidence_root':str(H.relative_to(R)),'GPU_used':False,'normal_default_changed':False}
state['updated_at']='2026-10-28';assert state['active_gpu_window']is None and state['owned_gpu_work_remaining']is False
put(state_path,state)
print(json.dumps(dict(passed=True,receipt=record,receipt_sha256=sha(R/record),GPU_used=False,normal_default_changed=False)))
