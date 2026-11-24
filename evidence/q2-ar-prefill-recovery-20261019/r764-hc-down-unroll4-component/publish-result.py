# SPDX-License-Identifier: MIT
"""Publish complete accepted HC numerical/timing evidence, including the slowdown."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
p = read(H / 'window-plan.json')
r = H / p['label']
v = read(H / 'verification.json')
q = read(r / 'independent-review.json')
replay = read(H / 'remote-full-array-replay.json')
assert v['passed'] and v['external_passed'] and q['passed'] and replay['identical_to_frozen_review']
assert v['full_array_CPU_replay'] and v['all_artifacts_rehashed_before_and_after_replay']
assert sha(r / 'strong-closure.json') == v['strong_sha256']
assert sha(r / 'release.json') == v['release_sha256']
component = q['component']
assert component['exact_bits'] and component['full_array_pairs'] == 120
assert component['fp64_witnesses'] == 216 and component['timed_complete_arrays'] == 168
assert component['payload_alignment'] == 256 and component['actual_graph_bank_alignment_verified']
pairs = component['timing']['pairs']
assert len(pairs) == 14 and sum(not x['warmup'] for x in pairs) == 12
measured = [x for x in pairs if not x['warmup']]


def rate(rows):
    assert rows and all(x['calls'] == 48 for x in rows)
    calls = sum(x['calls'] for x in rows)
    parent = sum(x['parent_ms'] for x in rows) / calls
    candidate = sum(x['fused_ms'] for x in rows) / calls
    return dict(parent_ms_per_call=parent, candidate_ms_per_call=candidate,
                latency_delta_percent=100 * (candidate / parent - 1))


timing = rate(measured)
orders = {str(first): rate([x for x in measured if x['first'] == first]) for first in (0, 1)}
assert timing['parent_ms_per_call'] == component['timing']['parent_ms_per_call']
assert timing['candidate_ms_per_call'] == component['timing']['fused_ms_per_call']
assert timing['latency_delta_percent'] == component['timing']['latency_delta_percent']
assert all(x['latency_delta_percent'] > 0 for x in orders.values())
assert timing['latency_delta_percent'] > 0
B = H.parent / 'r763-hc-down-unroll4-build-r2'
bp = read(B / 'masked-build-plan.json')
b = read(B / bp['label'] / 'workspace/build-receipt.json')
assert read(B / 'corrected-saved-CPU-artifact-review.json')['passed']
resources = {role: dict(function_bytes=x['ISA']['byte_size'], static_packets=x['ISA']['instruction_packets'],
    used_VGPR=x['metadata']['.vgpr_count'], descriptor_reserved_VGPR=x['descriptor_reserved_VGPR'],
    SGPR=x['metadata']['.sgpr_count'], LDS_bytes=x['metadata']['.group_segment_fixed_size'],
    scratch_bytes=x['metadata']['.private_segment_fixed_size']) for role, x in b['static_audit']['resources'].items()}
out = dict(passed=True, decision='NUMERICAL_GPU_PASS_OPERATOR_SLOWER_KEEP_OFF',
    actual_GPU_test=True, complete_array_pairs=120, selected_shape_array_pairs=104,
    native_fallback_array_pairs=16, FP64_witnesses=216, timed_complete_arrays=168,
    all_elements_bit_exact_to_parent=True, actual_graphs=3, actual_graph_arguments=32,
    changed_input_graphs_checked=True, payload_alignment=256, model_HC_pointer_alignment_measured=False,
    native_control_full_function_metadata_descriptor_exact=True, actual_CTests=10,
    timing=timing, whole_order_strata=orders, improving_pairs=component['timing']['improving_pairs'],
    measured_pairs=12, warmup_pairs_retained=2, all_samples_retained=True, resources=resources,
    resource_change_is_not_a_proven_silicon_cause=True, original_GPU_review_exit_code=0,
    masked_build_original_review_exit_code=1, corrected_saved_build_artifact_review_passed=True,
    all_build_and_postprocessing_failures_preserved=True,
    full_array_CPU_replay=True, identical_to_frozen_GPU_review=True,
    artifact_hashes_verified=v['artifact_hashes_verified'], external_retirement_passed=True,
    plan_sha256=sha(H / 'window-plan.json'), strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'], released_at=read(r / 'release.json')['released_at'],
    arrays_remote=replay['raw_arrays'], normal_default_changed=False,
    model_PP_TG_measured=False, quality_assessed=False, MTP_optimization_paused=True,
    new_quantization=False, future_grant=False, owned_GPU_work_remaining=False, goal_complete=False)
(H / 'result.json').write_text(json.dumps(out, indent=2) + '\n')
(R / 'docs/development/validation/qwen-hc-down-unroll4-component-r764-2026-11-05.json').write_bytes((H / 'result.json').read_bytes())
csv_path = D / 'HC-DOWN-UNROLL4-COMPONENT-R764-TIMINGS.csv'
with csv_path.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(pairs[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(pairs)
table = '\n'.join(f"| {x['timing_round']} | {x['warmup']} | {x['first']} | {x['parent_ms']/48:.9f} | {x['fused_ms']/48:.9f} |" for x in pairs)
text = f'''<!-- SPDX-License-Identifier: MIT -->
# R764: complete HC-down K16 unroll4 GPU qualification

Correctness passes; this specific variant is slower and stays OFF. Native
{timing['parent_ms_per_call']:.9f} to candidate {timing['candidate_ms_per_call']:.9f} ms/call:
{timing['latency_delta_percent']:+.6f}% latency. Only two of twelve measured pairs improve;
both order strata lose (+{orders['0']['latency_delta_percent']:.6f}% / +{orders['1']['latency_delta_percent']:.6f}%).
No model benchmark is needed for this unchanged slower component. There is no
new model tok/s, concurrency or task-quality claim from this synthetic fixture.

The sole numerical-body edit is compiler K16 unroll hint2to4. Original F16
operands, two ordered F32 chains, all barriers and both F32/half outputs stay.
120 complete array pairs (104 selected shape,16 separate native fallbacks),216
FP64 witnesses,168 timed-array comparisons, guards and three changed-input graphs
pass. All32 explicit graph arguments and256-byte payload origins are checked.
The HC model's actual pointer alignment is not claimed measured.

R763 compiles HIP and executes all10 CTests with zero skips. Its native control
copy has identical complete machine function, metadata and descriptor resources.
Used VGPR138to170, descriptor reservation248unchanged; static function3652to3756
bytes, scratch0 and LDS50688bytes. This does not prove an occupancy or stall cause.
The frozen build review remains exit1: a disassembly-header filename was included
in its digest. A separate saved CPU audit proves exact identity after one header
pathname substitution, with every instruction byte and complete linked image
checked. R762's missing temporary directory is fixed in the isolated CMake path;
its original failed CTest remains. No numerical oracle or tolerance was changed.

The GPU fixture and frozen GPU review exit0. All33 artifact hashes and unchanged
full-array CPU replay pass;two external retirement scans verify own groups/PIDs
absent, KFDempty and registry/boot/model-stat links. The collector's first saved
replay named the old reader; that failure is retained and corrected by filename
only, with no second GPU execution. Raw float arrays remain hash-bound remotely,
outside Git. Five-FD/port owner waivers remain leases=[]/ports=[];no waived scan
is claimed. Released at {out['released_at']};no future grant or owned GPU work.

## Every event pair

Each event measures48 complete calls. Both warmups remain visible. First0means
native first; first1means candidate first. Equal conditioning and three distinct
operand banks are unchanged from the complete retained HC protocol.

| Round | Warmup | First | Native ms/call | Candidate ms/call |
|---|---|---|---|---|
{table}

[Machine-readable result](../../../../../development/validation/qwen-hc-down-unroll4-component-r764-2026-11-05.json).
'''
(D / 'HC-DOWN-UNROLL4-COMPONENT-R764.md').write_text(text)
print(json.dumps(dict(passed=True, decision=out['decision'], timing=timing, orders=orders)))
