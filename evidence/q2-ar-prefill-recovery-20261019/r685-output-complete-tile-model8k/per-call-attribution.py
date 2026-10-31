# SPDX-License-Identifier: MIT
"""Retain ordinal target intervals without inventing tensor/DRAM identities."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
p = read(H / 'window-plan.json')
r = H / p['label']
assert read(H / 'verification.json')['passed'] and read(H / 'independent-exact-CPU-replay.json')['passed']
review = read(r / 'independent-review.json')
native, candidate = p['native_kernel'], p['candidate_kernel']
arms, traces, sequences, resources = [], [], [], []
for profile in review['profiles']:
    path = r / profile['path']
    assert sha(path) == profile['sha256']
    rows = sorted(csv.DictReader(path.open()), key=lambda x: (int(x['Start_Timestamp']), int(x['End_Timestamp'])))
    chunks, active = [], False
    for row in rows:
        if '::EmbedKernel(' in row['Kernel_Name']:
            if int(row['Grid_Size_X']) // 256 == 2048:
                chunks.append([])
                active = True
            else:
                active = False
        if active:
            chunks[-1].append(row)
    assert len(chunks) == 4
    selected, order, metadata = [], [], []
    for chunk in chunks:
        hits = [x for x in chunk if x['Kernel_Name'] in (native, candidate)]
        assert len(hits) == 36
        selected.append(hits)
        order.append([x['Kernel_Name'].replace(candidate, native) for x in chunk])
        metadata.append(sorted({tuple(x[k] for k in ['LDS_Block_Size', 'Scratch_Size', 'VGPR_Count', 'Accum_VGPR_Count', 'SGPR_Count']) for x in hits}))
    arms.append(selected)
    sequences.append(order)
    resources.append(metadata)
    traces.append(dict(path=profile['path'], sha256=sha(path)))
samples, chunks = [], []
for i, (control, new) in enumerate(zip(*arms, strict=True)):
    ca, cb = [], []
    for ordinal, (a, b) in enumerate(zip(control, new, strict=True)):
        x = int(a['End_Timestamp']) - int(a['Start_Timestamp'])
        y = int(b['End_Timestamp']) - int(b['Start_Timestamp'])
        ca.append(x)
        cb.append(y)
        samples.append(dict(context=2048 * (i + 1), ordinal=ordinal, control_ns=x, candidate_ns=y,
            delta_ns=y - x, control_dispatch_id=a['Dispatch_Id'], candidate_dispatch_id=b['Dispatch_Id']))
    chunks.append(dict(context=2048 * (i + 1), control_target_ns=sum(ca), candidate_target_ns=sum(cb),
        delta_ns=sum(cb) - sum(ca), first_dispatch_delta_ns=cb[0] - ca[0],
        remaining35_delta_ns=sum(cb[1:]) - sum(ca[1:]),
        faster_calls=sum(y < x for x, y in zip(ca, cb)), calls=36))
assert len(samples) == 144
target_delta = sum(x['delta_ns'] for x in samples)
ledger = review['profile_ledgers'][0]['interval_deltas_ns']
assert target_delta == review['profiles'][1]['target_ns'] - review['profiles'][0]['target_ns']
assert ledger['kernel_ns'] - ledger['overlap_ns'] + ledger['gap_ns'] == ledger['span_ns']
with (H / 'per-call-attribution.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(samples[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(samples)
out = dict(passed=True, GPU_used=False, traces=traces, source_review_sha256=sha(r / 'independent-review.json'),
    chunks=chunks, actual_target_dispatches_per_arm=144,
    full_normalized_prefill_sequence_equal=sequences[0] == sequences[1], observed_target_resources_by_arm=resources,
    target_delta_ns=target_delta, other_kernel_delta_ns=ledger['kernel_ns'] - target_delta,
    signed_interval_deltas_ns=ledger, closure_residual_ns=0,
    regression_not_confined_to_first_dispatch=all(x['remaining35_delta_ns'] > 0 for x in chunks),
    ordinal_pairing_is_not_observed_tensor_pointer_identity=True,
    synthetic_graph_event_and_model_kernel_intervals_have_different_timing_scope=True,
    physical_DRAM_or_cache_cause_measured=False, CPU_or_GPU_resource_cause_proven=False,
    actual_model_performance_measured_elsewhere='analysis.json',
    next='Keep the normal path. Reconcile real operand/producer/stream conditions with the isolated fixture before another trial of this exact specialization; no cold-start-only explanation or unchanged full-context retry.')
(H / 'per-call-attribution.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, chunks=chunks, target_delta_ns=target_delta,
    other_kernel_delta_ns=out['other_kernel_delta_ns'], sequence_equal=out['full_normalized_prefill_sequence_equal'])))
