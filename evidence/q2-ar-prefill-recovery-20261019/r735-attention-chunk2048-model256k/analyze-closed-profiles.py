# SPDX-License-Identifier: MIT
"""Retain the signed closed-profile counterevidence, without model token rates."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = H / 'closed-profile-costs.json'
    data, proof = read(source), read(H / 'actual-model-launch-proof.json')
    assert data['passed'] and proof['passed']
    assert data['plan_sha256'] == proof['plan_sha256'] == sha(H / 'window-plan.json')
    assert data['closed_case_reviews_sha256'] == proof['profile_case_reviews_sha256']
    assert data['frozen_profile_reviewer_sha256'] == sha(H / 'profile-review.py')
    extraction = read(H / 'closed-profile-costs-exit.json')
    assert extraction['actual_exit_code'] == 0
    assert extraction['source_sha256'] == sha(H / 'inspect-closed-profiles.py')
    assert not any(data[key] for key in ('new_GPU_work', 'model_throughput_assessed',
        'full_model_qualification_complete', 'quality_assessed', 'live_walk_samples_read'))
    arms = data['profiles']
    assert [arm['candidate'] for arm in arms] == [False, True]
    for arm in arms:
        assert len(arm['chunks']) == 128 and arm['target_calls'] == 1524
        assert sum(arm['prefill_durations_ns'].values()) == arm['prefill']['kernel_ns']
        assert sum(arm['target_durations_ns'].values()) == arm['target_ns']
        for i, point in enumerate(arm['chunks']):
            assert point['frontier'] == (i + 1) * 2048 and point['start_pos'] == i * 2048
            assert point['late_V'] is (i >= 32)
            assert point['target_calls'] == (0 if i == 0 else 12)
            assert type(point['target_ns']) is int and (point['target_ns'] > 0) == (i > 0)
            if i == 0:
                assert point['target_ns'] == 0
        assert sum(point['target_ns'] for point in arm['chunks']) == arm['target_ns']
    rows = [dict(context=a['frontier'], late_V=a['late_V'], calls=a['target_calls'],
        control_target_ns=a['target_ns'], candidate_target_ns=b['target_ns'],
        delta_ns=b['target_ns'] - a['target_ns'])
        for a, b in zip(arms[0]['chunks'], arms[1]['chunks'], strict=True)]
    groups = []
    for late, calls in ((False, 372), (True, 1152)):
        selected = [row for row in rows if row['late_V'] == late]
        before = sum(row['control_target_ns'] for row in selected)
        after = sum(row['candidate_target_ns'] for row in selected)
        assert sum(row['calls'] for row in selected) == calls
        groups.append(dict(late_V=late, calls=calls, control_ns=before,
            candidate_ns=after, delta_ns=after - before,
            latency_delta_percent=100 * (after - before) / before))
    ledger = data['complete_signed_ledger']
    intervals = ledger['interval_deltas_ns']
    target = sum(row['delta_ns'] for row in rows)
    assert ledger['kernel_delta_ns']['Attention complete early/late sparse'] == target
    assert sum(ledger['kernel_delta_ns'].values()) == intervals['kernel_ns']
    assert intervals['kernel_ns'] - intervals['overlap_ns'] + intervals['gap_ns'] == intervals['span_ns']
    assert ledger['closure_residual_ns'] == 0
    report = dict(passed=True, CPU_only=True, source_sha256=sha(source),
        extractor_sha256=sha(H / 'inspect-closed-profiles.py'), analyzer_sha256=sha(Path(__file__)),
        groups=groups, actual_frontiers=128, actual_target_calls_per_arm=1524,
        faster_contexts=sum(row['delta_ns'] < 0 for row in rows),
        slower_contexts=sum(row['delta_ns'] > 0 for row in rows),
        target_delta_ns=target, other_kernel_delta_ns=intervals['kernel_ns'] - target,
        signed_interval_deltas_ns=intervals, closure_residual_ns=0,
        model_throughput_assessed=False, full_model_qualification_complete=False,
        one_instrumented_run_per_arm=True, cause_identified=False, new_GPU_work=False)
    (H / 'closed-profile-analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    with (H / 'closed-profile-contexts.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
