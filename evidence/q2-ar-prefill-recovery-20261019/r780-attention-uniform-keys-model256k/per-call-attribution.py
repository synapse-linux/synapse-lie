# SPDX-License-Identifier: MIT
"""Retain every actual early/late attention interval after R780 closure.

Ordinal pairing is not evidence of equal tensor pointers or physical traffic.
The frozen numerical/dispatch reviewer remains the qualification authority.
"""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    plan = read(H / 'window-plan.json')
    root = H / plan['label']
    assert read(H / 'analysis.json')['passed']
    assert read(H / 'verification.json')['passed'] and read(H / 'verification.json')['external_passed']
    replay = read(H / 'independent-exact-CPU-replay.json')
    assert replay['passed'] and replay['saved_review_exactly_reproduced']
    review = read(root / 'independent-review.json')
    assert review['passed'] and review['actual_early_late_complete_chunk_attention_launches_verified']
    native_early, native_late = plan['native_early_kernel'], plan['native_attention_kernel']
    private_early, private_late = plan['candidate_early_kernel'], plan['candidate_attention_kernel']
    targets = {native_early, native_late, private_early, private_late}
    normalized_name = {private_early: native_early, private_late: native_late}
    arms, sequences, resources, trace_receipts = [], [], [], []
    metadata_fields = ['LDS_Block_Size', 'Scratch_Size', 'VGPR_Count', 'Accum_VGPR_Count', 'SGPR_Count']
    for profile in review['profiles']:
        path = root / profile['path']
        assert sha(path) == profile['sha256']
        with path.open() as source:
            rows = sorted(csv.DictReader(source), key=lambda row: (int(row['Start_Timestamp']), int(row['End_Timestamp'])))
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
        assert len(chunks) == 128
        selected, sequence, observed_resources = [], [], []
        for index, chunk in enumerate(chunks):
            hits = [row for row in chunk if row['Kernel_Name'] in targets]
            assert len(hits) == (0 if index == 0 else 12)
            if hits:
                late = index * 2048 >= 65536
                expected = ((private_late if late else private_early) if profile['candidate']
                            else (native_late if late else native_early))
                assert {row['Kernel_Name'] for row in hits} == {expected}
            selected.append(hits)
            sequence.append([normalized_name.get(row['Kernel_Name'], row['Kernel_Name']) for row in chunk])
            observed_resources.append(sorted({tuple(row[key] for key in metadata_fields) for row in hits}))
        assert sum(map(len, selected)) == profile['target_calls'] == 1524
        arms.append(selected)
        sequences.append(sequence)
        resources.append(observed_resources)
        trace_receipts.append(dict(path=profile['path'], sha256=profile['sha256']))
    samples, chunk_rows = [], []
    for index, (control, candidate) in enumerate(zip(*arms, strict=True)):
        before, after = [], []
        for ordinal, (a, b) in enumerate(zip(control, candidate, strict=True)):
            old = int(a['End_Timestamp']) - int(a['Start_Timestamp'])
            new = int(b['End_Timestamp']) - int(b['Start_Timestamp'])
            assert old > 0 and new > 0
            before.append(old)
            after.append(new)
            samples.append(dict(context=(index + 1) * 2048, late_V=index * 2048 >= 65536,
                ordinal=ordinal, control_ns=old, candidate_ns=new, delta_ns=new - old,
                control_dispatch_id=a['Dispatch_Id'], candidate_dispatch_id=b['Dispatch_Id']))
        chunk_rows.append(dict(context=(index + 1) * 2048, late_V=index * 2048 >= 65536,
            control_target_ns=sum(before), candidate_target_ns=sum(after), delta_ns=sum(after) - sum(before),
            faster_calls=sum(new < old for old, new in zip(before, after, strict=True)), calls=len(before)))
    assert len(samples) == 1524
    assert sum(not row['late_V'] for row in samples) == 372
    target_delta = sum(row['delta_ns'] for row in samples)
    assert target_delta == review['profiles'][1]['target_ns'] - review['profiles'][0]['target_ns']
    ledger = review['profile_ledgers'][0]
    intervals = ledger['interval_deltas_ns']
    assert ledger['closure_residual_ns'] == 0
    assert intervals['kernel_ns'] - intervals['overlap_ns'] + intervals['gap_ns'] == intervals['span_ns']
    assert sum(ledger['kernel_delta_ns'].values()) == intervals['kernel_ns']
    with (H / 'per-call-attribution.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(samples)
    out = dict(passed=True, GPU_used=False, traces=trace_receipts,
        source_review_sha256=sha(root / 'independent-review.json'), chunks=chunk_rows,
        actual_target_dispatches_per_arm=1524, early_calls_per_arm=372, late_calls_per_arm=1152,
        full_normalized_prefill_sequence_equal=sequences[0] == sequences[1],
        observed_target_resources_by_arm=resources,
        target_delta_ns=target_delta, other_kernel_delta_ns=intervals['kernel_ns'] - target_delta,
        signed_interval_deltas_ns=intervals, signed_per_kernel_deltas_ns=ledger['kernel_delta_ns'],
        closure_residual_ns=0, ordinal_pairing_is_not_observed_tensor_pointer_identity=True,
        synthetic_graph_event_and_model_kernel_intervals_have_different_timing_scope=True,
        physical_DRAM_or_cache_cause_measured=False, CPU_or_GPU_resource_cause_proven=False,
        actual_model_performance_measured_elsewhere='analysis.json',
        postprocessor_sha256=sha(Path(__file__)))
    (H / 'per-call-attribution.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(passed=True, GPU_used=False, calls=len(samples),
        target_delta_ns=target_delta, other_kernel_delta_ns=out['other_kernel_delta_ns'],
        sequence_equal=out['full_normalized_prefill_sequence_equal'])), flush=True)


if __name__ == '__main__':
    main()
