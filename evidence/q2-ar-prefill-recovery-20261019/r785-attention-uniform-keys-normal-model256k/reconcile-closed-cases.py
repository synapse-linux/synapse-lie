# SPDX-License-Identifier: MIT
"""Reconcile complete saved case witnesses after final review and exact CPU replay."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def case_proof(root, plan, indices):
    assert indices in ((2,), (2, 3), (4, 5))
    strong = read(root / 'strong-closure.json')
    reference = read(root / 'reference-frontiers.json')['points']
    assert [row['context'] for row in reference] == plan['depths'] == list(range(2048, 262145, 2048))
    hashes, runs = {}, []
    for index in indices:
        spec = plan['case_specs'][index]
        name = str(index) + '-' + spec['name'] + '-case-review.json'
        assert sha(root / name) == strong['artifact_hashes'][name]
        case = read(root / name)
        status = read(root / (str(index) + '-' + spec['name'] + '-exit.json'))
        assert status['actual_exit_code'] == status['model_exit_code'] == status['independent_case_review_exit'] == 0
        assert not status['model_timed_out'] and status['error'] is None
        assert case['case'] == spec['name'] and case['candidate'] is spec['candidate']
        assert case['predeclared_process_warmup'] is spec['warmup']
        assert case['performance_assessed'] is spec['measured']
        assert len(case['points']) == 128
        for actual, expected in zip(case['points'], reference, strict=True):
            assert actual['context'] == expected['context']
            assert len(actual['native_output_ids']) == 128
            assert actual['native_output_ids'] == expected['native_output_ids']
            assert all(type(actual[key]) is int and actual[key] > 0 for key in ('prefill_ns', 'decode_ns'))
        hashes[name] = sha(root / name)
        runs.append(case)
    if len(runs) == 2:
        for a, b in zip(runs[0]['points'], runs[1]['points'], strict=True):
            assert a['physical_input_sha256'] == b['physical_input_sha256']
            assert a['native_output_ids'] == b['native_output_ids']
    return dict(passed=True, plan_sha256=sha(H / 'window-plan.json'),
        complete_original_model_walks=len(indices), frontiers_per_walk=128,
        full_output_streams=128 * len(indices), output_IDs_per_stream=128,
        all_output_streams_match_fixed_reference=True, closed_case_reviews_sha256=hashes,
        reference_sha256=sha(root / 'reference-frontiers.json'), new_GPU_work=False,
        model_throughput_assessed=False, source='Final strong-bound collected cases after exact frozen-review replay',
        source_sha256=sha(Path(__file__)))


def main():
    plan = read(H / 'window-plan.json')
    root = H / plan['label']
    verified, replay = read(H / 'verification.json'), read(H / 'independent-exact-CPU-replay.json')
    assert verified['passed'] and verified['external_passed']
    assert replay['passed'] and replay['saved_review_exactly_reproduced']
    assert read(root / 'strong-closure.json')['passed'] and read(root / 'release.json')['passed']
    assert read(H / 'actual-model-launch-proof.json')['passed']
    assert read(H / 'closed-profile-costs.json')['passed']
    for name, indices in [('closed-control-warmup-proof.json', (2,)),
                          ('closed-warmup-pair-proof.json', (2, 3)),
                          ('first-measured-pair-proof.json', (4, 5))]:
        proof = case_proof(root, plan, indices)
        path = H / name
        if path.exists():
            previous = read(path)
            assert previous['passed'] and previous['plan_sha256'] == proof['plan_sha256']
            assert previous['closed_case_reviews_sha256'] == proof['closed_case_reviews_sha256']
        else:
            with path.open('x') as stream:
                json.dump(proof, stream, indent=2)
                stream.write('\n')
    print(json.dumps(dict(passed=True, complete_case_groups=3, GPU_used=False,
        model_or_reviewer_changed=False, final_rate_publication_pending=True)))


if __name__ == '__main__':
    main()
