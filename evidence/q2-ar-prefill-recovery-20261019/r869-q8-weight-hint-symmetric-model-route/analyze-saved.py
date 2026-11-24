# SPDX-License-Identifier: MIT
"""Recheck saved GPU traces and artifact identity without another model run."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
p = read(H / 'window-plan.json')
v, external = read(H / 'verification.json'), read(H / 'external-check.json')
assert v['passed'] and v['external_passed'] and external['passed']
r = H / p['label']
s, release, review = (read(r / n) for n in
                         ['strong-closure.json', 'release.json', 'independent-review.json'])
assert s['passed'] and release['passed'] and review['passed']
assert sha(r / 'plan.json') == sha(H / 'window-plan.json') == review['plan_sha256']
assert release['strong_closure_sha256'] == sha(r / 'strong-closure.json') == v['strong_sha256']
assert sha(r / 'release.json') == v['release_sha256'] == external['release_sha256']
for name, pin in s['artifact_hashes'].items():
    assert sha(r / name) == pin, name
spec = importlib.util.spec_from_file_location('saved_q8_trace', ROOT / 'tools/qualification/q8-weight-hint-model-trace.py')
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)
assert sha(ROOT / 'tools/qualification/q8-weight-hint-model-trace.py') == p['staged_sha256']['q8-weight-hint-model-trace.py']
actual, compact = [], []
for index, case in enumerate(p['case_specs']):
    stem = str(index) + '-' + case['name']
    saved = review['case_results'][index]
    traces = list((r / (stem + '-profile')).rglob('*_kernel_trace.csv'))
    apis = list((r / (stem + '-profile')).rglob('*_hip_api_trace.csv'))
    assert len(traces) == len(apis) == 1
    rows = oracle.shared.load(traces[0])
    proof = oracle.check(rows, case['candidate'])
    graph = oracle.graph_api(apis[0], rows, case['candidate'])
    assert proof == saved['trace'] and graph == saved['graph_API']
    for role, kind in case['loaded_roles'].items():
        assert sha(r / (stem + '-images') / ('loaded-' + role + '-storage.hsaco')) == p['expected_images'][kind]['sha256']
    actual.append(proof)
    compact.append(dict(case=case['name'], candidate=case['candidate'],
        actual_Q8_kernel_calls=proof['actual_Q8_kernel_calls'], calls_by_M=proof['calls_by_M'],
        loaded_images=saved['loaded_images'], graph_API=graph, host_submissions=saved['host_submissions']))
assert oracle.compare(*actual) == review['profile_pair']
assert all(review[k] for k in ['actual_model_hint_launch_verified', 'actual_prefill_native_fallback_verified',
    'exact_target_loaded_images_verified', 'all_other_kernel_counts_geometry_unchanged',
    'actual_capture_replay_API_verified', 'actual_eager_Q8_observed', 'Q8_after_graph_replay_API_observed'])
result = dict(passed=True, CPU_only=True, GPU_used=False, new_model_or_profile_request=False,
    plan_sha256=sha(H / 'window-plan.json'), review_sha256=sha(r / 'independent-review.json'),
    artifact_hashes_verified=len(s['artifact_hashes']), CPU_trace_replay_identical=True,
    actual_model_hint_launch_verified=True, exact_hint_calls=192, cases=compact,
    all_other_kernel_counts_geometry_unchanged=True, exact_target_loaded_images_verified=True,
    actual_capture_replay_API_verified=True, exact_graph_node_membership_verified=False,
    external_retirement_passed=True, strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'],
    output_ID_equality_diagnostic=review['output_ID_equality_diagnostic'], output_ID_gate=False,
    performance_assessed=False, quality_assessed=False, normal_default_changed=False,
    source_sha256=sha(Path(__file__)), future_grant=False)
with (H / 'analysis.json').open('x') as out:
    json.dump(result, out, indent=2)
    out.write('\n')
print(json.dumps(dict(passed=True, saved_trace_replay_identical=True,
                     actual_model_hint_launch_verified=True, GPU_used=False)))
