# SPDX-License-Identifier: MIT
"""Independently verify published model rates, frozen data and selected builds."""
import csv
import hashlib
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())

def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def check(want, got):
    assert math.isclose(float(want), got, rel_tol=1e-12, abs_tol=1e-10), (want, got)

p = read(H / 'window-plan.json')
root = H / p['label']
review = read(root / 'independent-review.json')
result = read(H / 'result.json')
v = read(H / 'verification.json')
replay = read(H / 'independent-exact-CPU-replay.json')
assert sha(H / 'window-plan.json') == (H / 'window-plan.sha256').read_text().strip() == result['plan_sha256']
assert result == read(R / 'docs/development/validation/qwen-output-complete-tile-model8k-r685-2026-10-31.json')
assert review['passed'] and replay['passed'] and replay['saved_review_exactly_reproduced']
assert replay['frozen_reviewer_changed'] is False
assert result['actual_model_test'] and result['exact_CPU_replay'] and result['external_retirement_passed']
assert result['decision'] == 'RETAIN_NORMAL_MODEL_PP_REGRESSION'
assert result['normal_promotion'] is False and result['retain_for_unchanged_full_context_retry'] is False
assert result['selected_normal_changed'] is False and result['full_context_tested'] is False
assert result['quality_assessed'] is False and result['minimum_gain_threshold'] is None
assert result['excluded_samples'] == 0 and result['post_hoc_context_fitting'] is False
assert not result['owned_GPU_work_remaining'] and not result['future_grant']
runs = [run for run in review['runs'] if run['performance_assessed']]
assert [run['case'] for run in runs] == ['control-a', 'candidate-a', 'candidate-b', 'control-b']

def rate(rows, key, tokens):
    return Fraction(len(rows) * tokens * 10**9, sum(row[key] for row in rows))

for phase, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
    arm_rows = {arm: [point for run in runs if run['candidate'] is arm for point in run['points']]
                for arm in [False, True]}
    arm_rates = {arm: rate(rows, key, tokens) for arm, rows in arm_rows.items()}
    check(arm_rates[False], result['aggregate'][phase]['control_tps'])
    check(arm_rates[True], result['aggregate'][phase]['candidate_tps'])
    check(100 * (arm_rates[True] / arm_rates[False] - 1), result['aggregate'][phase]['delta_percent'])
    for suffix in ['a', 'b']:
        times = {arm: sum(row[key] for row in next(run for run in runs if run['case'] == arm + '-' + suffix)['points'])
                 for arm in ['control', 'candidate']}
        check(100 * (Fraction(times['control'], times['candidate']) - 1), result['order_pair_delta_percent'][phase][suffix])
    for index, row in enumerate(result['per_context']):
        assert row['context'] == (index + 1) * 2048
        rates = {arm: rate([run['points'][index] for run in runs if run['candidate'] is arm], key, tokens)
                 for arm in [False, True]}
        check(rates[False], row['control'][phase])
        check(rates[True], row['candidate'][phase])
        check(100 * (rates[True] / rates[False] - 1), row[phase + '_delta_percent'])
assert result['aggregate']['PP']['delta_percent'] < 0
assert all(value < 0 for value in result['order_pair_delta_percent']['PP'].values())
assert all(row['PP_positive_pairs'] == 0 for row in result['per_context'])

for index in range(4):
    rows = [run['points'][index] for run in review['runs']]
    assert all(len(row['native_output_ids']) == 128 for row in rows)
    for key in ['physical_input_sha256', 'native_output_ids']:
        assert all(row[key] == rows[0][key] for row in rows)
assert result['actual_private_launches_OFF_ON'] == [0, 144]
for profile in review['profiles']:
    for chunk in profile['chunks']:
        assert chunk['target_calls'] == 36
        assert chunk['complete_tile_calls'] == (36 if profile['candidate'] else 0)
        assert chunk['native_calls'] == (0 if profile['candidate'] else 36)

strong = read(root / 'strong-closure.json')
release = read(root / 'release.json')
external = read(H / 'external-check.json')
assert strong['passed'] and release['passed'] and strong['independent_review_exit_code'] == 0
assert sha(root / 'strong-closure.json') == v['strong_sha256'] == result['strong_sha256'] == release['strong_closure_sha256']
assert sha(root / 'release.json') == v['release_sha256'] == result['release_sha256'] == external['release_sha256']
assert external['passed'] and len(external['scans']) == 2
assert all(not scan['kfd'] and not scan['owned_pids'] and not any(scan['groups'].values()) for scan in external['scans'])
assert len(strong['artifact_hashes']) == 147
for name, expected in strong['artifact_hashes'].items():
    file = R / p['local_inputs'][name] if name == 'qwen-bench' else root / name
    assert sha(file) == expected, name
for mapping in ['source_sha256', 'analysis_source_sha256', 'current_source_sha256', 'binary_source_sha256_at_build']:
    for path, expected in p[mapping].items():
        assert sha(R / path) == expected, (mapping, path)

calls = list(csv.DictReader((H / 'per-call-attribution.csv').open()))
assert len(calls) == 144
attribution = read(H / 'per-call-attribution.json')
assert attribution['passed'] and attribution['full_normalized_prefill_sequence_equal']
assert sum(int(row['delta_ns']) for row in calls) == result['signed_profile_target_delta_ns'] == attribution['target_delta_ns']
for chunk in attribution['chunks']:
    subset = [row for row in calls if int(row['context']) == chunk['context']]
    assert len(subset) == 36
    assert sum(int(row['delta_ns']) for row in subset) == chunk['delta_ns']
    assert int(subset[0]['delta_ns']) == chunk['first_dispatch_delta_ns']
    assert sum(int(row['delta_ns']) for row in subset[1:]) == chunk['remaining35_delta_ns'] > 0
ledger = result['signed_profile_interval_deltas_ns']
assert result['signed_profile_target_delta_ns'] + result['signed_other_kernel_delta_ns'] == ledger['kernel_ns']
assert ledger['span_ns'] == ledger['kernel_ns'] - ledger['overlap_ns'] + ledger['gap_ns']
assert attribution['closure_residual_ns'] == result['signed_profile_closure_residual_ns'] == 0
assert not attribution['physical_DRAM_or_cache_cause_measured']
for raw, suffix, expected_rows in [('samples.csv', 'SAMPLES', 24), ('context-orders.csv', 'ORDERS', 4), ('per-call-attribution.csv', 'PROFILE-CALLS', 144)]:
    assert sha(H / raw) == sha(D / ('OUTPUT-COMPLETE-TILE-MODEL8K-R685-' + suffix + '.csv'))
    assert len(list(csv.DictReader((H / raw).open()))) == expected_rows

build = read(E / 'r684-output-complete-tile-model-preparation/build-receipt.json')
binding = read(E / 'r684-output-complete-tile-model-preparation/binding-verification.json')
assert build['passed'] and binding['passed'] and build['CPU_CTests'] == 12
assert binding['qualified_object_refusals'] + binding['unknown_role_refusals'] + binding['unsupported_scope_refusals'] == 13
assert build['actual_public_runtime_target_host_objects_built'] and build['public_numerical_sources_not_recompiled']
for entry in [*build['binaries'].values(), *build['archives'].values()]:
    assert sha(R / entry['path']) == entry['sha256'], entry['path']
for path, expected in build['source_sha256'].items():
    assert sha(R / path) == expected, path
current = read(E / 'CURRENT.json')
before = json.loads(subprocess.check_output(['git', 'show', 'HEAD:evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'], cwd=R))
for key in ['selected_build', 'selected_normal_build', 'selected_artifacts', 'latest_canonical_C1_AR_points', 'latest_canonical_C1_AR_points_scope']:
    assert current[key] == before[key], key
for entry in current['selected_normal_build']['binaries'].values():
    assert sha(R / entry['path']) == entry['sha256'], entry['path']
assert current['latest_release']['release_sha256'] == result['release_sha256']
output = dict(passed=True, integer_duration_rates_rederived=True, all24_samples_and4_contexts_preserved=True,
    all144_profile_calls_and_signed_ledger_verified=True, artifact_hashes_reverified=147,
    exact_saved_CPU_replay_verified=True, frozen_source_and_inputs_unchanged=True,
    actual_public_binding_and_built_archives_verified=True, normal_selection_and_canonical_rates_unchanged=True,
    source_sha256={name: sha(H / name) for name in ['analyze-result.py', 'context-orders.py', 'per-call-attribution.py', 'publish-result.py', 'reconcile-documents.py', 'verify-result.py']},
    new_GPU_work=False, model_promotion=False, goal_complete=False)
(H / 'publication-verification.json').write_text(json.dumps(output, indent=2) + '\n')
print(json.dumps(output))
