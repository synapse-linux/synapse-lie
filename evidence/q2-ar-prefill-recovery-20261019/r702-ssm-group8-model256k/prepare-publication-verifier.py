# SPDX-License-Identifier: MIT
"""Prepare the independent full-curve verifier without reading active results."""
import ast
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
source = H.parent / 'r701-ssm-group8-model8k/verify-result.py'
committed = subprocess.check_output(['git', 'show', '06995adc1:' + str(source.relative_to(R))], cwd=R)
assert source.read_bytes() == committed
text = source.read_text().replace('qwen-ssm-group8-model8k-r701', 'qwen-ssm-group8-model256k-r702')
text = text.replace('SSM-GROUP8-MODEL8K-R701', 'SSM-GROUP8-MODEL256K-R702')
text = text.replace("result['full_context_tested'] is False", "result['full_context_tested'] is True")
text = text.replace('range(4)', 'range(128)').replace('[0, 144]', '[0, 4608]')
text = text.replace('len(samples) == 24', 'len(samples) == 768').replace('len(calls) == 144', 'len(calls) == 4608')
text = text.replace('actual_target_calls_and_all24_samples_verified', 'actual_target_calls_and_all768_samples_verified')
start = text.index("delta = result['aggregate']['PP']['delta_percent']")
end = text.index('for index in range(128):', start)
text = text[:start] + '''# Independently apply the frozen rule, without importing the publisher.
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
''' + text[end:]
anchor = "normal = read(E / 'r654-ssm-grid4-normal-preparation/build-receipt.json')"
assert text.count(anchor) == 1
extra = '''# Independently cross-check every serialized order and every visible table row.
order_rows = list(csv.DictReader((H / 'context-orders.csv').open()))
assert len(order_rows) == len(result['context_orders']) == 128
counts = {phase: dict(both_positive=0, both_negative=0, opposed=0, includes_tie=0)
          for phase in ['PP', 'AR']}
for encoded, actual in zip(order_rows, result['context_orders'], strict=True):
    assert int(encoded['context']) == actual['context']
    signs = {'PP': [], 'AR': []}
    for suffix, order in [('a', 'AB'), ('b', 'BA')]:
        index = p['depths'].index(actual['context'])
        old = next(run for run in runs if run['case'] == 'control-' + suffix)['points'][index]
        new = next(run for run in runs if run['case'] == 'candidate-' + suffix)['points'][index]
        for phase, key in [('PP', 'prefill_ns'), ('AR', 'decode_ns')]:
            a, b = old[key], new[key]
            assert actual[order][phase + '_control_ns'] == int(encoded[order + '_' + phase + '_control_ns']) == a
            assert actual[order][phase + '_candidate_ns'] == int(encoded[order + '_' + phase + '_candidate_ns']) == b
            equal(100 * (Fraction(a, b) - 1), actual[order][phase + '_delta_percent'])
            equal(actual[order][phase + '_delta_percent'], float(encoded[order + '_' + phase + '_delta_percent']))
            sign = (a > b) - (a < b)
            assert actual[order][phase + '_sign'] == int(encoded[order + '_' + phase + '_sign']) == sign
            signs[phase].append(sign)
    for phase, pair in signs.items():
        category = 'both_positive' if pair == [1, 1] else 'both_negative' if pair == [-1, -1] else 'opposed' if pair[0] * pair[1] < 0 else 'includes_tie'
        counts[phase][category] += 1
assert counts == result['context_order_sign_counts']
report = (D / 'SSM-GROUP8-MODEL256K-R702.md').read_text()
for point in result['per_context']:
    line = f"| {point['context']//1024}K | {point['control']['PP']:.3f} | {point['candidate']['PP']:.3f} | {point['PP_delta_percent']:+.6f}% | {point['control']['AR']:.4f} | {point['candidate']['AR']:.4f} | {point['AR_delta_percent']:+.6f}% |"
    assert report.count(line) == 1
    assert sum(int(row['context']) == point['context'] for row in calls) == 36
rate_checks = read(H / 'postprocessing-rate-checks.json')
policy_checks = read(H / 'postprocessing-decision-checks.json')
assert rate_checks['passed'] and rate_checks['actual_R702_qualification'] is False
assert rate_checks['points'] == 128 and rate_checks['raw_warmup_and_measured_samples'] == 768
assert rate_checks['all128_AB_BA_PP_AR_strata_checked'] and rate_checks['all9_order_sign_pairs_checked']
for name, want in rate_checks['source_sha256'].items():
    assert sha(H / name) == want, name
assert policy_checks['passed'] and policy_checks['tested_source_sha256'] == sha(H / 'publish-result.py')
'''
text = text.replace(anchor, extra + anchor)
ast.parse(text)
assert not (H / 'verify-result.py').exists()
(H / 'verify-result.py').write_text(text)
print('Prepared independent128-context,768-sample,4608-pair verification; no model results read or published.')
