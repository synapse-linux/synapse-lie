# SPDX-License-Identifier: MIT
"""Check final source, actual test receipts, publication and current-state consistency."""
import ast, csv, hashlib, json, re
from pathlib import Path
import xml.etree.ElementTree as ET

H = Path(__file__).resolve().parent
R, E = H.parents[2], H.parent
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
source = [*R.glob('tools/qualification/hc-next-weights*'),
    *R.glob('tools/qualification/test-hc-next-weights*'),
    R / 'tools/qualification/prepare-hc-next-weights.py',
    R / 'tools/qualification/review-hc-next-weights.py',
    R / 'tools/qualification/hc_next_weights/CMakeLists.txt',
    R / 'tools/qualification/hc_next_weights_gpu/CMakeLists.txt']
source = [p for p in source if p.is_file()]
for p in source:
    assert 'SPDX-License-Identifier: MIT' in p.read_text()[:400], p
    if p.suffix == '.py': ast.parse(p.read_bytes())
h765 = E / 'r765-hc-next-weights-preparation'
for mode in ('normal', 'sanitized'):
    x = read(h765 / ('host-' + mode + '.json'))
    assert x['passed'] and x['actual_programs_run'] == 4 and not x['GPU_used']
    assert all(q['actual_exit_code'] == 0 for q in x['commands'])
h766 = E / 'r766-hc-next-weights-build'; p766 = read(h766 / 'masked-build-plan.json')
w766 = h766 / p766['label'] / 'workspace'
assert read(h766 / 'verification.json')['passed']
tests = ET.parse(w766 / 'CTest.xml').getroot().findall('testcase')
assert len(tests) == 10 and all(not any(t.find(k) is not None for k in ('failure', 'error', 'skipped')) for t in tests)
assert read(w766 / 'build-receipt.json')['native_control_function_metadata_descriptor_exact']
h767 = E / 'r767-hc-next-weights-qualifier-build'
assert read(h767 / 'verification.json')['passed'] is False
assert read(h767 / 'verification.json')['external_passed']
assert read(h767 / 'actual-masked-build-driver-result.json')['actual_child_exit_code'] == 1
h768 = E / 'r768-hc-next-weights-qualifier-build-r2'; p768 = read(h768 / 'masked-build-plan.json')
w768 = h768 / p768['label'] / 'workspace'
assert read(h768 / 'verification.json')['passed']
assert sha(w768 / 'retained/candidate.o') == sha(w766 / 'candidate.o')
assert sha(w768 / 'retained/expected-hc-pair.hsaco') == sha(w766 / 'expected-hc-pair.hsaco')
assert (w768 / 'tools/qualification/hc-next-weights-gpu.cpp').read_bytes() == (R / 'tools/qualification/hc-next-weights-gpu.cpp').read_bytes()
direct = read(H / 'reader-direct-tests.json')
assert len(direct) == 4 and all(q['actual_exit_code'] == 0 for q in direct)
test_count = 0
for q in direct:
    text = (H / (q['name'] + '.stderr')).read_text()
    match = re.search(r'Ran (\d+) tests?', text)
    assert match and '\nOK\n' in text, q['name']
    test_count += int(match.group(1))
assert read(H / 'reader-tests-thermal/result.json')['exit_code'] == 5
result = read(H / 'result.json')
assert result['passed'] and result['exact_parent_array_pairs'] == 96
assert result['fp64_witness_values'] == 737856 and result['favorable_pairs'] == 0
assert result['latency_change_percent'] > 0 and not result['model_candidate_connected']
assert result['verification']['passed'] and result['verification']['external_passed']
current = read(E / 'CURRENT.json')
assert current['selected_normal_build']['qualification'] == 'R758'
assert current['latest_release']['release_sha256'] == result['verification']['release_sha256']
for name in ('active_runtime', 'active_window', 'active_CPU_completion_worker', 'active_masked_build', 'active_component_scope'):
    assert current[name] is None
assert current['owned_gpu_work_remaining'] is current['owned_GPU_work_remaining'] is False
assert current['runtime']['state'] == 'no_owned_work' and current['pending_normal_Q8_model'] is None
assert current['latest_current_phase_attribution']['source_R758_final_review_pending'] is False
d = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
with (d / 'HC-NEXT-WEIGHTS-COMPONENT-R769-TIMINGS.csv').open() as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 8 and sum(q['warmup'] == 'False' for q in rows) == 6
assert 'R769' in (d / 'LATEST-EXPERIMENT-TESTS.md').read_text()
provenance = read(R / 'third_party/gufo/qwen-hc-next-weights.json')
assert provenance['GPU_numerics_qualified'] and provenance['operator_performance_measured']
assert not provenance['default_enabled'] and not provenance['model_caller_integrated']
for name, want in provenance['source_sha256'].items(): assert sha(R / name) == want, name
out = dict(passed=True, GPU_used=False, actual_reader_unittest_cases=test_count,
    actual_CTests=10, actual_GPU_pairs=96, saved_CPU_replay_passed=True,
    unchanged_numerical_object_verified=True, negative_candidate_OFF=True,
    current_state_consistent=True, source_sha256={str(p.relative_to(R)): sha(p) for p in source})
(H / 'final-check.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
