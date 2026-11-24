# SPDX-License-Identifier: MIT
"""Retain source/host/static qualification without claiming device performance."""
import base64,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
x=read(H/'ISA-audit.json');assert x['passed'] and x['native_GPU_functions_and_complete_metadata_exact']
for p,want in x['source_sha256'].items():assert sha(R/p)==want
for key in ['numerical_object','candidate_module','parent_module']:
    assert sha(R/x[key]['path'])==x[key]['sha256']
for name,code in [('build-thermal',0),('test-thermal',0),('audit-thermal',1),('rebuild-thermal',0),
                  ('audit-final-thermal',1),('audit-corrected-thermal',1),('audit-complete-thermal',0)]:
    assert read(H/name/'result.json')['exit_code']==code
cpu=max(v for name in ['build-thermal','test-thermal','audit-thermal','rebuild-thermal',
    'audit-final-thermal','audit-corrected-thermal','audit-complete-thermal']for k,v in read(H/name/'result.json')['peak_c'].items()if 'hwmon6/'in k)
assert cpu<98
native=x['native_metadata'];candidate=x['candidate_metadata']
report=dict(schema='lie.qwen.q8-ar-weight-address-preparation.v1',passed=True,GPU_used=False,local_GPU_visibility_masked=True,
    source_intake='docs/development/validation/qwen-current-ar-fixed-path-intake-2026-10-30.json',
    actual_selected_Q8_input_diagnostic_ms=8.791658,actual_selected_Q8_input_kernel_share_percent=25.664,
    hypothesis='Original AoS weight loads use a bounded 32-bit buffer address;input loads,DP4A,F32 products,ordered FMA,LDS/barrier and butterfly remain',
    actual_C17_borrowed_span_entry_reused=True,supported_shapes=[dict(k=2560,m=m,rows=1,threads=64,weight_bytes=m*80*34)for m in [16384,13312]],
    descriptor_advertised_maximum_bytes=16384*80*34,
    descriptor_scope='Fixed maximum avoids hidden gridDim kernargs; actual C17 shape/grid/span contract and exhaustive offsets keep every read within the borrowed tensor,including the smaller shape',
    source_sha256=x['source_sha256'],numerical_object=x['numerical_object'],candidate_module=x['candidate_module'],parent_module=x['parent_module'],
    native_GPU_functions_and_full_metadata_exact=96,host_CTests=6,normal_and_ASan_UBSan=True,
    offsets_checked_per_mode=9502720,code_words_checked_per_mode=19005440,accepted_actual_entries_per_mode=2,pre_enqueue_refusals_per_mode=40,
    original_C17_vector_policy_passed=True,sticky_error_preserved=True,
    native_static_packets=x['ISA']['native']['instruction_packets'],candidate_static_packets=x['ISA']['buffer']['instruction_packets'],
    native_metadata=native,candidate_metadata=candidate,numerical_operations=x['numerical_operations'],VOPD_both_slots_counted=True,
    no_new_weight_or_activation_encoding=True,new_precision_narrowing=False,additional_weight_mirror_bytes=0,
    native_conditional_branch_compiles_out=True,normal_default_changed=False,
    failures_retained=[dict(exit_code=1,reason='gridDim resource bound added hidden kernargs;24-byte original ABI gate refused',correction='Fixed admitted maximum resource; actual source/grid bounds independently checked'),
        dict(exit_code=1,reason='Reader counted only first VOPD slot;comparison omitted dual multiply operations',correction='Count both independently named slots;explicit controls and independent expected operation totals pass'),
        dict(exit_code=1,reason='Reader expected JSON from two unchanged human-readable original-policy tests',correction='Require all six actual CTest passes,four JSON proofs and both original-policy sentinels')],
    CPU_peak_C=cpu,CPU_limit_C=98,actual_GPU_numerics_verified=False,actual_GPU_graphs_verified=False,
    actual_loaded_module_verified=False,actual_operator_timing_measured=False,actual_model_launch_verified=False,
    bandwidth_bound_verdict=None,occupancy_measured=False,measured_gain=None,
    remaining_gate='After R601 full closure, bind this exact object/image to full original-byte/numerical/FP64/graph/loaded-module and complete operator timing qualification;only a qualified useful shape can proceed to shared ordinary-AR caller/model PP2048/TG128',
    R601_GPU_window_unchanged=True,selected='R584',MTP_optimization_paused=True,goal_complete=False,future_grant=False)
receipt=R/'docs/development/validation/qwen-q8-ar-weight-address-preparation-2026-10-30.json'
receipt.write_text(json.dumps(report,indent=2)+'\n');(H/'result.json').write_bytes(receipt.read_bytes())
parent=R/'third_party/gufo/qwen-q8-k-cooperative.json';p=read(parent)
prov=dict(SPDX_License_Identifier='MIT',upstream=p['upstream'],source_pin=p['source_pin'],parent_provenance=str(parent.relative_to(R)),
    adaptation='Private original-AoS weight-address delivery; original shared two-wave dot body and its copyright/license remain',
    source_files=list(x['source_sha256']),source_sha256=x['source_sha256'],private_entry='lie_qualify_q8_ar_weight_buffer',
    normal_model_default=False,actual_GPU_qualified=False,receipt=str(receipt.relative_to(R)),receipt_sha256=sha(receipt))
prov['SPDX-License-Identifier']=prov.pop('SPDX_License_Identifier')
(R/'third_party/gufo/qwen-q8-ar-weight-address.json').write_text(json.dumps(prov,indent=2)+'\n')
log=R/'build/q2-q8-ar-weight-address-r603/Testing/Temporary/LastTest.log'
(H/'actual-CTest.log').write_bytes(log.read_bytes())
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
text=f'''<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 AR weight-address preparation — R603

The private source/host/ISA block closes. No GPU command, numerical acceptance,
operator or model timing, default promotion or MTP change is claimed. R584 stays
selected while the independent R601 full256K comparison continues.

## Reached operator and isolated axis

R602 binds the actual selected one-row Q8 K2560 consumer to 48 calls in each
saved 8K diagnostic step: 36 at M16384 and 12 at M13312. It costs 8.791658 ms,
25.664% of that control step's kernel sum. Native code already loads code words
in 64-bit pairs. This is a weight-address hypothesis, not a claim that native
uses byte loads or that these cold timings measure sustained AR throughput.

The common body retains original 34-byte Q8_0 blocks and Q8_1 inputs, two waves,
five groups per producer, DP4A, F32 product materialization, ten ordered group
updates, original butterfly and one CTA barrier. Only weight code/scale loads
use a buffer resource and bounded uint32 offsets. Input delivery is unchanged.
No extra format, quantization, mirror, host preparation or lossy conversion is
introduced. New capability code compiles out of all 96 existing native entries.

The private entry reuses the existing C17 shape/span/alignment/disjointness
validator and exact launch/error recorder. Original native admission and
ordinary-session selection are unchanged. A future actual-model caller must
explicitly exclude MTP, even if an MTP request submits one row.

The descriptor advertises the maximum admitted 44,564,480 bytes, without reading
`gridDim` and adding implicit kernargs. For the smaller 36,208,640-byte tensor,
the existing checked grid and exhaustive owner map keep every actual read within
its own borrowed span. Hardware descriptor bounds are not the smaller tensor's
logical bounds. The graph/geometry and span gates must remain mandatory.

## Completed local gates

Six normal/ASan/UBSan CTests pass. Each mode checks 9,502,720 block offsets and
19,005,440 code-word positions against independent original 64-bit coordinates,
with exact unique ownership of all 80 blocks/four code owners per output row.
The actual borrowed entry accepts both shapes, rejects 40 malformed bindings,
preserves sticky launch failures and passes the retained original vector policy.

All 96 original GPU functions retain exact full ELF instruction bytes and
complete ABI/resource metadata. The complete private module adds one function.
Both native and private remain three-pointer/24-byte ABI, wave32, block64,
2560-byte LDS, zero scratch/spills and one barrier.

| Static field | Selected native | Private buffer |
|---|---:|---:|
| Packets | {report['native_static_packets']} | {report['candidate_static_packets']} |
| VGPR | {native['.vgpr_count']} | {candidate['.vgpr_count']} |
| SGPR | {native['.sgpr_count']} | {candidate['.sgpr_count']} |
| LDS bytes | 2560 | 2560 |
| Scratch/spills | 0 | 0 |

Packet counts include both return blocks and exclude alignment padding.
VOPD counts as one packet but its two numerical slots are audited separately:
both bodies have ten DP4A, six F32 multiplies, nine FMAC and five reduction-add
operations. Static scheduling and resource counts do not establish dynamic cost,
occupancy, numerical parity or speed. Extra packets are retained honestly.

## Preserved corrections and next gate

The initial gridDim version failed the strict ABI gate before any device use.
The fixed-bound version retains the original ABI. Two independent reader errors
also remain: first-slot-only VOPD counting and expecting JSON from unchanged
human-readable policy tests. Corrected full operation/actual-test checks pass;
no numerical contract or benchmark gate was relaxed. CPU peak {cpu:.3f} C stays
below the local 98 C bound, with device visibility masked throughout.

After R601 closes, qualify this exact object/module using raw encoded weight
transport, complete arrays/FP64, negative/tail/alignment cases, changed-input
replays, actual graph arguments/edges and loaded-module identity. Measure full
operators at both reached shapes, retaining warmups and both orders; numerical
success or lower address cost alone cannot promote it. A useful qualified shape
then needs the shared ordinary-AR model caller and matched PP2048/TG128 result.

[Receipt](../../../../../development/validation/qwen-q8-ar-weight-address-preparation-2026-10-30.json).
'''
(D/'Q8-AR-WEIGHT-ADDRESS-R603.md').write_text(text)
for p in H.glob('*ISA.txt'):
    raw=p.read_bytes();p.with_name(p.name+'.raw.json').write_text(json.dumps(dict(original=p.name,sha256=sha(p),bytes=len(raw),encoding='base64',
        base64=base64.b64encode(raw).decode(),reason='Preserve exact emitted disassembly including whitespace.'),indent=2)+'\n')
f=R/'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json';c=read(f)
old={k:c.get(k)for k in ['active_gpu_window','active_runtime','latest_release','selected','selected_build']}
c['r603']=dict(receipt=str(receipt.relative_to(R)),sha256=sha(receipt),host_CTests=6,unchanged_native_GPU_functions=96,
    numerical_object=x['numerical_object'],candidate_module=x['candidate_module'],GPU_qualified=False,model_selected=False)
c['parallel_CPU_completed_block']='R603 private original-Q8 AR weight-address source/host/ISA preparation;no new GPU admission/default'
assert old=={k:c.get(k)for k in old};f.write_text(json.dumps(c,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(dict(passed=True,local_source_block_closed=True,host_CTests=6,native_GPU_functions_exact=96,
    packets=[report['native_static_packets'],report['candidate_static_packets']],new_GPU_work=False,R601_owner_unchanged=True)))
