# SPDX-License-Identifier: MIT
"""Independent artifact, interval arithmetic, oracle and unchanged-selection audit."""
import ast
import csv
import hashlib
import json
import math
import re
import statistics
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


def old(path):
    return subprocess.check_output(['git', 'show', '68062c456:' + path], cwd=R, text=True)


def functions(source):
    return {x.name: ast.dump(x) for x in ast.parse(source).body if isinstance(x, ast.FunctionDef)}


p = read(H / 'window-plan.json')
root = H / p['label']
r = read(H / 'result.json')
s = read(root / 'strong-closure.json')
release = read(root / 'release.json')
ext = read(H / 'external-check.json')
v = read(H / 'verification.json')
replay = read(H / 'remote-full-array-replay.json')
q = read(root / 'independent-review.json')['case_results']['numerical']
assert r['passed'] and r['observation_qualified'] and q['stage_intervals_qualified']
assert r['actual_GPU_test'] and not r['operator_performance_assessed'] and not r['optimization_speedup_claim']
assert sha(H / 'window-plan.json') == sha(root / 'plan.json') == s['plan_sha256'] == r['plan_sha256']
assert sha(root / 'strong-closure.json') == release['strong_closure_sha256'] == r['strong_sha256'] == v['strong_sha256']
assert sha(root / 'release.json') == ext['release_sha256'] == r['release_sha256'] == v['release_sha256']
assert s['passed'] and s['independent_review_exit_code'] == 0 and release['passed']
assert not release['future_grant'] and ext['passed'] and len(ext['scans']) == 2
assert all(not x['kfd'] and not x['owned_pids'] and not any(x['groups'].values()) for x in ext['scans'])
assert replay['passed'] and replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified'] == s['artifact_hashes'] and len(s['artifact_hashes']) == 38
for name, digest in s['artifact_hashes'].items():
    if Path(name).name != 'arrays.bin.gz':
        assert sha(root / name) == digest, name
for mapping in [p['source_sha256'], p['analysis_source_sha256']]:
    for path, digest in mapping.items():
        assert sha(R / path) == digest, path
assert q['full_array_pairs'] == 22 and q['fp64_witness_pairs'] == 44
assert q['graph_replays'] == 3 and q['timed_complete_array_comparisons'] == 48
assert q['changed_graph_coefficients_independently_checked']['coefficient_values'] == 122880
measured = [x for x in q['timing']['pairs'] if not x['warmup']]
assert len(measured) == 6
native = sum(Fraction(str(x['native_ms'])) for x in measured) / 18
marked = sum(Fraction(str(x['candidate_ms'])) for x in measured) / 18
for expected, actual in [(native, r['native_complete_operator_ms']), (marked, r['marked_complete_operator_ms']),
                         (100 * (marked / native - 1), r['instrumentation_perturbation_percent'])]:
    assert math.isclose(float(expected), actual, abs_tol=1e-12, rel_tol=1e-12)
assert q['instrumentation_perturbation']['qualified'] and q['timer_calibration']['qualified']
rows = [x for x in q['stage_records'] if x['kind'] == 1 and x['index'] >= 2]
assert len(rows) == 6 and all(x['rows'] == 2048 and x['waves'] == 8192 for x in rows)
for key, value in r['measured_per_wave_intervals'].items():
    values = [x[key]['median'] * 1000 for x in rows]
    assert value['median_of_round_medians'] == statistics.median(values)
    assert value['minimum_round_median'] == min(values) and value['maximum_round_median'] == max(values)
    assert not value['additive_operator_latency']
for source, target, count in [('samples.csv', 'SSM-CURRENT-STAGES-R695-SAMPLES.csv', 8),
                              ('intervals.csv', 'SSM-CURRENT-STAGES-R695-INTERVALS.csv', 19)]:
    assert sha(H / source) == sha(D / target)
    with (H / source).open() as stream:
        assert len(list(csv.DictReader(stream))) == count
assert read(R / 'docs/development/validation/qwen-ssm-current-stages-r695-2026-10-31.json') == r
a = read(E / 'r694-current-ssm-stage-preparation/ISA-audit.json')
assert a['passed'] and a['exact_native_functions'] == 28 and a['exact_native_metadata']
for role, vgpr in [('parent', 211), ('candidate', 212)]:
    row = a['resources'][role]
    assert row['metadata']['.vgpr_count'] == vgpr and row['reserved_VGPR'] == 248
    assert row['metadata']['.group_segment_fixed_size'] == 49152
    for field in ['.private_segment_fixed_size', '.vgpr_spill_count', '.sgpr_spill_count']:
        assert row['metadata'][field] == 0
    assert row['ISA']['instructions']['v_wmma_f32_16x16x16_f16'] == 64
    assert row['ISA']['instructions']['s_barrier'] == 2
assert a['image']['sha256'] == r['loaded_image']['sha256']
path = 'tools/qualification/review-ssm-wave16.py'
before_helpers, after_helpers = functions(old(path)), functions((R / path).read_text())
helpers = ['header_check', 'required_store_check', 'chunk_check', 'pair_check', 'witness_check',
           'timing_check', 'conditioning_check', 'compact_bindings', 'compact_spans', 'compact_nodes',
           'compact_edges', 'compact_graph_check', 'log_check']
assert all(before_helpers[name] == after_helpers[name] for name in helpers)
for path in ['tools/qualification/review-ssm-stages.py', 'tools/qualification/review-ssm-q8-tap-cache.py',
             'tools/qualification/kernel-stage-capture.hpp', 'tools/qualification/kernel-stage-mark.hpp']:
    assert (R / path).read_text() == old(path), path
assert len(re.findall(r'\d+/9 Test .*?Passed', (E / 'r694-current-ssm-stage-preparation/CTest-r4.log').read_text())) == 9
assert len(re.findall(r'\d+/20 Test .*?Passed', (H / 'qualifier-CTest-r2.log').read_text())) == 20
assert read(H / 'method-thermal/result.json')['exit_code'] == 0
assert read(H / 'freeze-control-thermal/result.json')['exit_code'] == 0
assert read(H / 'qualifier-build-r2-thermal/result.json')['exit_code'] == 0
state = read(E / 'CURRENT.json')
before = json.loads(old('evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'))
for key in ['selected_build', 'selected_normal_build', 'selected_artifacts', 'latest_canonical_C1_AR_points',
            'latest_canonical_C1_AR_points_scope', 'latest_model_qualification', 'latest_operator_qualification',
            'latest_model_origin_capture']:
    assert state[key] == before[key], key
for pin in read(E / 'r654-ssm-grid4-normal-preparation/build-receipt.json')['binaries'].values():
    assert sha(R / pin['path']) == pin['sha256']
assert state['latest_release']['release_sha256'] == r['release_sha256']
assert state['latest_stage_observation']['label'] == 'R695'
assert state['next'] == state['next_action'] == state['current_work'] == r['next']
assert not state['owned_gpu_work_remaining'] and state['active_gpu_window'] is None and state['runtime'] is None
out = dict(passed=True, GPU_used=False, all37_local_artifacts_rehashed=True,
    full_remote_array_replay_and_all38_hashes_verified=True, fraction_timing_arithmetic=True,
    all8_timing_pairs_and19_stage_records_preserved=True, interval_medians_independently_verified=True,
    original13_numerical_graph_timing_helpers_AST_exact=True,
    original_clock_coefficient_capture_and_marker_sources_exact=True,
    native_module_and_resource_envelope_verified=True,
    normal_binaries_selection_and_canonical_rates_unchanged=True, latest_model_and_speed_candidate_unchanged=True,
    frozen_source_unchanged=True, source_sha256={'verify.py': sha(Path(__file__)), 'publish.py': sha(H / 'publish.py')})
(H / 'publication-verification.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
