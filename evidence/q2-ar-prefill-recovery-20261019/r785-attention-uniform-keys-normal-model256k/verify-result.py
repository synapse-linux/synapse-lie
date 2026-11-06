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
assert result == read(R / 'docs/development/validation/qwen-attention-uniform-keys-normal-model256k-r785-2026-11-06.json')
assert sha(H / 'window-plan.json') == result['plan_sha256'] == (H / 'window-plan.sha256').read_text().strip()
assert result['passed'] and review['passed'] and v['passed'] and v['external_passed']
assert read(H / 'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert result['normal_promotion'] is False and result['normal_default_changed'] is False
assert p['candidate_is_normal_default'] is True and p['same_binary'] is False
assert p['variant_environment_variable'] is None
assert result['diagnostic_environment'] is None
assert result['same_binary_OFF_ON'] is False and result['actual_model_test'] is True
assert result['shared_C17_model_entry_verified'] is True
assert result['full_context_tested'] is True and result['quality_assessed'] is False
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
# Independently apply the frozen rule, without importing the publisher.
delta = result['aggregate']['PP']['delta_percent']
orders = result['order_pair_delta_percent']['PP']
positive = delta > 0 and orders['a'] > 0 and orders['b'] > 0
negative = delta < 0 and orders['a'] < 0 and orders['b'] < 0
ar = result['aggregate']['AR']['delta_percent']
ar_orders = result['order_pair_delta_percent']['AR']
ar_hold = ar < 0 and ar_orders['a'] < 0 and ar_orders['b'] < 0
choice = result['decision']
assert choice['retain_PP_positive'] is positive
assert choice['AR_guard_negative_both_orders'] is ar_hold
assert choice['retain_for_normal_delivery'] is (positive and not ar_hold)
assert choice['normal_artifact_promoted'] is False
assert choice['minimum_gain_threshold'] is None and not choice['post_hoc_context_selector']
assert choice['state'] == ('RETAIN_FULL_CONTEXT_PP_POSITIVE' if positive else
    'FULL_CONTEXT_MODEL_PP_NEGATIVE' if negative else 'FULL_CONTEXT_MODEL_PP_MIXED')
assert len(result['per_context']) == len(p['depths']) == 128
assert p['depths'] == list(range(2048, 262145, 2048))
assert len(review['runs']) == 6 and all(len(x['points']) == 128 for x in review['runs'])
for index in range(128):
    points = [run['points'][index] for run in review['runs']]
    assert all(len(x['native_output_ids']) == 128 for x in points)
    for key in ['physical_input_sha256', 'native_output_ids']:
        assert all(x[key] == points[0][key] for x in points)
assert result['actual_uniform_launches_by_arm'] == [0, 1524]
for profile in review['profiles']:
    assert profile['target_calls'] == 1524 and len(profile['chunks']) == 128
    assert sum(chunk['specialized_early_calls'] for chunk in profile['chunks']) == (372 if profile['candidate'] else 0)
    for index, chunk in enumerate(profile['chunks']):
        late = index * 2048 >= 65536
        assert chunk['frontier'] == (index + 1) * 2048
        assert chunk['start_pos'] == index * 2048 and chunk['late_V'] is late
        assert chunk['target_calls'] == (0 if index == 0 else 12)
        assert chunk['native_dense_calls'] == (12 if index == 0 else 0)
        assert chunk['chunk_specialized_calls'] == (12 if profile['candidate'] and index else 0)
        assert chunk['native_early_calls'] == (12 if not profile['candidate'] and index and not late else 0)
        assert chunk['native_late_calls'] == (12 if not profile['candidate'] and late else 0)
for index, spec in enumerate(p['case_specs']):
    command = read(r / (str(index) + '-' + spec['name'] + '-command.json'))
    assert 'LIE_DIAG_ATTENTION_QK_TAGGED' not in command['env_delta']
    assert command['same_binary'] is False
    assert 'LIE_DIAG_ATTENTION_UNIFORM_KEYS' not in command['env_delta']
    assert command['argv'][7 if spec['profiled'] else 0] == str(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / p['label'] / spec['binary'])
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
    assert sha(R / p['local_inputs'][name] if name in ('qwen-control', 'qwen-candidate') else r / name) == want, name
for field in ['source_sha256', 'current_source_sha256', 'analysis_source_sha256']:
    for name, want in p[field].items():
        assert sha(R / name) == want, (field, name)
normal_source = read(E / 'r758-q8-cu-normal-model256k/window-plan.json')
assert p['binary_source_sha256_at_build']['control'] == normal_source['current_source_sha256']
assert p['binary_source_sha256_at_build']['candidate'] == p['source_sha256']
build_root = E / 'r784-attention-uniform-keys-normal-build-r3'
build_plan = read(build_root / 'masked-build-plan.json')
build_root = build_root / build_plan['label']
build_receipt = read(build_root / 'workspace/build-receipt.json')
assert sha(build_root / 'workspace/build-receipt.json') == p['build_receipt_sha256']
assert build_receipt['binaries']['captured']['sha256'] == p['candidate_binary_sha256']
for pin in [*build_receipt['archives'].values(), *build_receipt['binaries'].values()]:
    assert sha(build_root / 'workspace' / pin['path']) == pin['sha256']
samples = list(csv.DictReader((H / 'samples.csv').open()))
assert len(samples) == 768
for run in review['runs']:
    for point in run['points']:
        row, = [x for x in samples if x['case'] == run['case'] and int(x['context']) == point['context']]
        assert int(row['prefill_ns']) == point['prefill_ns'] and int(row['decode_ns']) == point['decode_ns']
calls = list(csv.DictReader((H / 'per-call-attribution.csv').open()))
assert len(calls) == 1524 and sum(int(x['delta_ns']) for x in calls) == result['signed_profile_target_delta_ns']
ledger = result['signed_profile_interval_deltas_ns']
assert result['signed_other_kernel_delta_ns'] + result['signed_profile_target_delta_ns'] == ledger['kernel_ns']
assert ledger['kernel_ns'] - ledger['overlap_ns'] + ledger['gap_ns'] == ledger['span_ns']
for source, ending in [('samples.csv', 'SAMPLES.csv'), ('context-orders.csv', 'ORDERS.csv'), ('per-call-attribution.csv', 'PROFILE-CALLS.csv')]:
    assert (H / source).read_bytes() == (D / ('ATTENTION-UNIFORM-KEYS-NORMAL-MODEL256K-R785-' + ending)).read_bytes()
    assert b'\r\n' not in (H / source).read_bytes()
# Independently cross-check every serialized order and every visible table row.
order_rows = list(csv.DictReader((H / 'context-orders.csv').open()))
assert len(order_rows) == 256 and len(result['context_orders']) == 128
encoded_orders = {(int(row['context']), row['order']): row for row in order_rows}
assert len(encoded_orders) == 256
assert set(encoded_orders) == {(n, order) for n in p['depths'] for order in ['AB', 'BA']}
counts = {phase: dict(both_positive=0, both_negative=0, opposed=0, includes_tie=0)
          for phase in ['PP', 'AR']}
for actual in result['context_orders']:
    signs = {'PP': [], 'AR': []}
    for suffix, order in [('a', 'AB'), ('b', 'BA')]:
        encoded = encoded_orders[actual['context'], order]
        index = p['depths'].index(actual['context'])
        old = next(run for run in runs if run['case'] == 'control-' + suffix)['points'][index]
        new = next(run for run in runs if run['case'] == 'candidate-' + suffix)['points'][index]
        for phase, key in [('PP', 'prefill_ns'), ('AR', 'decode_ns')]:
            a, b = old[key], new[key]
            assert actual[order][phase + '_control_ns'] == int(encoded[phase + '_control_ns']) == a
            assert actual[order][phase + '_candidate_ns'] == int(encoded[phase + '_candidate_ns']) == b
            equal(100 * (Fraction(a, b) - 1), actual[order][phase + '_delta_percent'])
            equal(actual[order][phase + '_delta_percent'], float(encoded[phase + '_delta_percent']))
            sign = (a > b) - (a < b)
            assert actual[order][phase + '_sign'] == int(encoded[phase + '_sign']) == sign
            signs[phase].append(sign)
    for phase, pair in signs.items():
        category = 'both_positive' if pair == [1, 1] else 'both_negative' if pair == [-1, -1] else 'opposed' if pair[0] * pair[1] < 0 else 'includes_tie'
        counts[phase][category] += 1
assert counts == result['context_order_sign_counts']
report = (D / 'ATTENTION-UNIFORM-KEYS-NORMAL-MODEL256K-R785.md').read_text()
for point in result['per_context']:
    line = f"| {point['context']//1024}K | {point['control']['PP']:.3f} | {point['candidate']['PP']:.3f} | {point['PP_delta_percent']:+.6f}% | {point['control']['AR']:.4f} | {point['candidate']['AR']:.4f} | {point['AR_delta_percent']:+.6f}% |"
    assert report.count(line) == 1
    assert sum(int(row['context']) == point['context'] for row in calls) == (0 if point['context'] == 2048 else 12)
rate_checks = read(H / 'postprocessing-checks.json')
assert rate_checks['passed'] and not rate_checks['new_model_qualification']
assert not rate_checks['current_R785_model_results_read']
assert rate_checks['all128_context_rates_and_orders_match'] and rate_checks['all768_samples_accounted']
for name, want in rate_checks['source_sha256'].items():
    assert sha(R / name) == want, name
policy_path = E / 'r702-ssm-group8-model256k/publish-result.py'
policy_checks = read(policy_path.with_name('postprocessing-decision-checks.json'))
assert policy_checks['passed'] and policy_checks['tested_source_sha256'] == sha(policy_path)
assert result['comparison_policy_source_sha256'] == sha(policy_path)
assert result['publisher_source_sha256'] == sha(H / 'publish-result.py')
normal_dir = E / 'r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace'
normal = read(normal_dir / 'build-receipt.json')
for pin in [*normal['archives'].values(), *normal['binaries'].values()]:
    assert sha(normal_dir / pin['path']) == pin['sha256'], pin['path']
# Reconcile earlier closed-case observations with the final strong-bound data.
for filename, hashes in [('actual-model-launch-proof.json', 'profile_case_reviews_sha256'),
                         ('first-measured-pair-proof.json', 'closed_case_reviews_sha256'),
                         ('closed-control-warmup-proof.json', 'closed_case_reviews_sha256'),
                         ('closed-warmup-pair-proof.json', 'closed_case_reviews_sha256')]:
    prior = read(H / filename)
    assert prior['passed'] and prior['plan_sha256'] == result['plan_sha256']
    for name, digest in prior[hashes].items():
        assert strong['artifact_hashes'][name] == digest == sha(r / name), name
prior = read(H / 'closed-profile-costs.json')
assert prior['passed'] and prior['plan_sha256'] == result['plan_sha256']
assert prior['complete_signed_ledger'] == review['profile_ledgers'][0]
for before, after in zip(prior['profiles'], review['profiles'], strict=True):
    assert before['target_ns'] == after['target_ns']
    assert before['prefill_durations_ns'] == after['prefill_durations_ns']
    assert before['trace_sha256'] == after['sha256']
checks = read(H / 'final-verifier-preparation.json')
assert checks['passed'] and checks['tested_source_sha256'] == sha(Path(__file__))
assert checks['unchanged_independent_integer_arithmetic']
assert checks['premature_verification_refused'] and not checks['current_model_outputs_read']
# Verify the aggregate visible row independently as well as every context row.
pp, ar = result['aggregate']['PP'], result['aggregate']['AR']
aggregate_line = f"| Aggregate | {pp['control_tps']:.3f} | {pp['candidate_tps']:.3f} | {pp['delta_percent']:+.6f}% | {ar['control_tps']:.4f} | {ar['candidate_tps']:.4f} | {ar['delta_percent']:+.6f}% |"
assert report.count(aggregate_line) == 1
driver = read(H / 'actual-window-driver-result.json')
assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
out = dict(passed=True, GPU_used=False, integer_ns_rates_and_orders_independently_verified=True,
    actual_selector_all8_cases_verified=True, actual_target_calls_and_all768_samples_verified=True,
    all_frozen_sources_and_artifacts_rehashed=True, normal_R757_unchanged=True,
    signed_ledger_closure_residual_ns=0, no_fitted_selector=True, no_arbitrary_gain_floor=True,
    earlier_closed_case_evidence_exactly_reconciled=True, all_visible_context_and_aggregate_rows_verified=True,
    plan_sha256=result['plan_sha256'], result_sha256=sha(H / 'result.json'),
    report_sha256=sha(D / 'ATTENTION-UNIFORM-KEYS-NORMAL-MODEL256K-R785.md'), future_grant=False)
(H / 'publication-verification.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out), flush=True)
