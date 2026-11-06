# SPDX-License-Identifier: MIT
"""Bind every published sample and source-work budget to independent saved data."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parent
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


audit = E/'r785-attention-uniform-keys-normal-model256k/review-recovery'
proof = read(audit/'recovery-proof.json')
review_path = audit/'corrected-independent-review.json'
assert sha(review_path) == proof['corrected_review_sha256']
review = read(review_path)
assert review['passed'] and review['all_physical_prefixes_and_full_native_outputs_checked']
assert len(review['runs']) == 6
with (audit/'samples.csv').open() as f:
    samples = list(csv.DictReader(f))
expected_cases = ['control-warmup', 'candidate-warmup', 'control-a', 'candidate-a', 'candidate-b', 'control-b']
assert [q['case'] for q in review['runs']] == expected_cases
assert len(samples) == 768
for run in review['runs']:
    rows = [q for q in samples if q['case'] == run['case']]
    assert len(rows) == len(run['points']) == 128
    assert [int(q['context']) for q in rows] == list(range(2048, 262145, 2048))
    for actual, expected in zip(rows, run['points'], strict=True):
        assert actual['candidate'] == str(run['candidate'])
        assert actual['performance_assessed'] == str(run['performance_assessed'])
        assert actual['predeclared_process_warmup'] == str(run['predeclared_process_warmup'])
        assert int(actual['context']) == expected['context']
        for name in ('prefill_ns', 'decode_ns'):
            assert int(actual[name]) == expected[name] > 0
        assert float(actual['pp_tps']) == expected['pp_tps']
        assert float(actual['tg_tps']) == expected['tg_tps']
roles = read(H/'roles-and-source-budgets.json')
for q in roles['logical_budgets']:
    a = (q['context']-2048)//4
    # Count distinct causal complete-key levels, including nonuniform endpoints,
    # rather than enumerating each of2048 query rows as the publisher does.
    per_level = Counter({a: 3, a+512: 1})
    per_level.update({k: 4 for k in range(a+1, a+512)})
    assert sum(per_level.values()) == 2048
    scored_keys = sum(k*count for k, count in per_level.items() if k > 512)
    assert q['logical_score_write_bytes'] == 12*scored_keys*4
    assert q['logical_F32_FMA_terms'] == 12*scored_keys*512
    assert q['logical_four_query_key_requests_bytes'] == 12*128*2*sum(k for k in range(a+1, a+513) if k > 512)
    assert q['live_F16_key_bytes_per_sparse_layer'] == q['context']//4*256
assert sha(H/'analysis.json') == roles['analysis_sha256']
assert sha(H/'publish.py') == roles['source_sha256']
result = dict(passed=True, all768_saved_samples_match_hash_pinned_corrected_review=True,
              all128_source_budgets_match_independent_causal_level_arithmetic=True,
              original_failed_review_verdict_preserved=proof['original_review_exit_code']==1,
              source_sha256=sha(Path(__file__)),
              input_sha256={str(p.relative_to(H.parents[2])): sha(p) for p in
                [review_path, audit/'recovery-proof.json', audit/'samples.csv',
                 H/'roles-and-source-budgets.json', H/'model-delivery-reconciliation.json']},
              GPU_started=False, normal_selected_changed=False, future_grant=False)
(H/'publication-verification.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({k: v for k, v in result.items() if k != 'input_sha256'}))
