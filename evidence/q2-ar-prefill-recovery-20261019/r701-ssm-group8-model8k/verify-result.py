# SPDX-License-Identifier: MIT
"""Independent integer-time verification of model publication and retirement."""
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_text())
def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()
def equal(expected, actual):
    assert math.isclose(float(expected), actual, rel_tol=1e-12, abs_tol=1e-10), (expected, actual)
def rate(rows, key, tokens):
    assert rows and all(type(x[key]) is int and x[key] > 0 for x in rows)
    return Fraction(len(rows) * tokens * 10**9, sum(x[key] for x in rows))

p = read(H / 'window-plan.json')
r = H / p['label']
result = read(H / 'result.json')
review, v = read(r / 'independent-review.json'), read(H / 'verification.json')
assert result == read(R / 'docs/development/validation/qwen-ssm-group8-model8k-r701-2026-11-01.json')
assert sha(H / 'window-plan.json') == result['plan_sha256'] == (H / 'window-plan.sha256').read_text().strip()
assert result['passed'] and review['passed'] and v['passed'] and v['external_passed']
assert read(H / 'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert result['normal_promotion'] is False and result['normal_default_changed'] is False
assert result['full_context_tested'] is False and result['quality_assessed'] is False
assert result['minimum_gain_threshold'] is None and result['excluded_samples'] == 0
assert result['post_hoc_context_fitting'] is False and not result['owned_GPU_work_remaining']
runs = [x for x in review['runs'] if x['performance_assessed']]
assert [x['case'] for x in runs] == ['control-a', 'candidate-a', 'candidate-b', 'control-b']
for phase, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
    arms = {arm: rate([point for run in runs if run['candidate'] is arm for point in run['points']], key, tokens) for arm in [False, True]}
    equal(arms[False], result['aggregate'][phase]['control_tps'])
    equal(arms[True], result['aggregate'][phase]['candidate_tps'])
    equal(100 * (arms[True] / arms[False] - 1), result['aggregate'][phase]['delta_percent'])
    for suffix in ['a', 'b']:
        times = {arm: sum(x[key] for x in next(run for run in runs if run['case'] == arm + '-' + suffix)['points']) for arm in ['control', 'candidate']}
        equal(100 * (Fraction(times['control'], times['candidate']) - 1), result['order_pair_delta_percent'][phase][suffix])
    for index, point in enumerate(result['per_context']):
        assert point['context'] == (index + 1) * 2048
        values = {arm: rate([run['points'][index] for run in runs if run['candidate'] is arm], key, tokens) for arm in [False, True]}
        equal(values[False], point['control'][phase])
        equal(values[True], point['candidate'][phase])
        equal(100 * (values[True] / values[False] - 1), point[phase + '_delta_percent'])
delta = result['aggregate']['PP']['delta_percent']
orders = result['order_pair_delta_percent']['PP']
if delta > 0 and all(x > 0 for x in orders.values()):
    assert result['decision'] == 'POSITIVE_MODEL_RETAIN_FULL_CONTEXT_GATE_PENDING'
elif delta < 0 and all(x < 0 for x in orders.values()):
    assert result['decision'] == 'MODEL_NEGATIVE_RETAIN_POSITIVE_COMPONENT'
else:
    assert result['decision'] == 'MIXED_MODEL_RETAIN_CONTEXT_AND_ORDER_EVIDENCE'

for index in range(4):
    points = [run['points'][index] for run in review['runs']]
    assert all(len(x['native_output_ids']) == 128 for x in points)
    for key in ['physical_input_sha256', 'native_output_ids']:
        assert all(x[key] == points[0][key] for x in points)
assert result['actual_private_launches_OFF_ON'] == [0, 144]
for profile in review['profiles']:
    for chunk in profile['chunks']:
        assert chunk['target_calls'] == 36
        assert chunk['group8_calls'] == (36 if profile['candidate'] else 0)
        assert chunk['native_calls'] == (0 if profile['candidate'] else 36)
for index, spec in enumerate(p['case_specs']):
    command = read(r / (str(index) + '-' + spec['name'] + '-command.json'))
    assert command['env_delta']['LIE_DIAG_SSM_GROUP8'] == ('1' if spec['candidate'] else '0')
    assert 'LIE_DIAG_OUTPUT_COMPLETE_TILE' not in command['env_delta']

strong, release = read(r / 'strong-closure.json'), read(r / 'release.json')
external = read(H / 'external-check.json')
assert strong['passed'] and release['passed'] and strong['independent_review_exit_code'] == 0
assert sha(r / 'strong-closure.json') == result['strong_sha256'] == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(r / 'release.json') == result['release_sha256'] == v['release_sha256'] == external['release_sha256']
assert external['passed'] and len(external['scans']) == 2
assert all(not x['owned_pids'] and not x['kfd'] and not any(x['groups'].values()) for x in external['scans'])
assert len(strong['artifact_hashes']) == v['artifact_hashes_verified'] == result['artifact_hashes_verified']
for name, want in strong['artifact_hashes'].items():
    assert sha(R / p['local_inputs'][name] if name == 'qwen-bench' else r / name) == want, name
for field in ['source_sha256', 'current_source_sha256', 'binary_source_sha256_at_build', 'analysis_source_sha256']:
    for name, want in p[field].items():
        assert sha(R / name) == want, (field, name)
samples = list(csv.DictReader((H / 'samples.csv').open()))
assert len(samples) == 24
for run in review['runs']:
    for point in run['points']:
        row, = [x for x in samples if x['case'] == run['case'] and int(x['context']) == point['context']]
        assert int(row['prefill_ns']) == point['prefill_ns'] and int(row['decode_ns']) == point['decode_ns']
calls = list(csv.DictReader((H / 'per-call-attribution.csv').open()))
assert len(calls) == 144 and sum(int(x['delta_ns']) for x in calls) == result['signed_profile_target_delta_ns']
ledger = result['signed_profile_interval_deltas_ns']
assert result['signed_other_kernel_delta_ns'] + result['signed_profile_target_delta_ns'] == ledger['kernel_ns']
assert ledger['kernel_ns'] - ledger['overlap_ns'] + ledger['gap_ns'] == ledger['span_ns']
for source, ending in [('samples.csv', 'SAMPLES.csv'), ('context-orders.csv', 'ORDERS.csv'), ('per-call-attribution.csv', 'PROFILE-CALLS.csv')]:
    assert (H / source).read_bytes() == (D / ('SSM-GROUP8-MODEL8K-R701-' + ending)).read_bytes()
    assert b'\r\n' not in (H / source).read_bytes()
normal = read(E / 'r654-ssm-grid4-normal-preparation/build-receipt.json')
for pin in [*normal['archives'].values(), *normal['binaries'].values()]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
driver = read(H / 'actual-window-driver-result.json')
assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
out = dict(passed=True, GPU_used=False, integer_ns_rates_and_orders_independently_verified=True,
    actual_selector_all8_cases_verified=True, actual_target_calls_and_all24_samples_verified=True,
    all_frozen_sources_and_artifacts_rehashed=True, normal_R654_unchanged=True,
    signed_ledger_closure_residual_ns=0, no_fitted_selector=True, no_arbitrary_gain_floor=True,
    plan_sha256=result['plan_sha256'], result_sha256=sha(H / 'result.json'),
    report_sha256=sha(D / 'SSM-GROUP8-MODEL8K-R701.md'), future_grant=False)
(H / 'publication-verification.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out), flush=True)
