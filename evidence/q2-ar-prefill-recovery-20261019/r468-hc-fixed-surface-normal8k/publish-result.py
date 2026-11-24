# SPDX-License-Identifier: MIT
"""Publish the closed normal-delivery comparison without changing its review."""
import ast
import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
load = lambda path: json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def retained_function(path, name, replacements):
    """Change only the declared cell-count assertions, never rate arithmetic."""
    text = path.read_text()
    node = next(n for n in ast.parse(text).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    source = ast.get_source_segment(text, node)
    for old, new in replacements:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    scope = dict(math=math, hashlib=hashlib, json=json)
    exec(compile(source, str(path) + ':four-cell-publication', 'exec'), scope)
    return scope[name]


OLD407 = H.parent / 'r407-indexer-carry-normal256k/publish-result.py'
OLD421 = H.parent / 'r421-indexer-query-reuse4-model256k/publish-result.py'
retained_pins = load(H.parent / 'r463-hc-fixed-surface-model256k/publication-method.json')
assert retained_pins['passed'] and not retained_pins['GPU_used']
for prior in [OLD407, OLD421]:
    assert sha(prior) == retained_pins['source_sha256'][str(prior.relative_to(R))]
base = module('retained_csv_writer', OLD407)
throughput = retained_function(OLD407, 'throughput_tables', [
    ("assert len(review['points']) == 128", "assert len(review['points']) == 4"),
    ("assert all(len(run['points']) == 128 for run in runs)",
     "assert all(len(run['points']) == 4 for run in runs)"),
    ("assert len(samples) == 768 and sum(row['measured'] for row in samples) == 512",
     "assert len(samples) == 24 and sum(row['measured'] for row in samples) == 16"),
])
aggregate = retained_function(OLD421, 'aggregate', [
    ("assert all(len(run['points']) == 128 for run in runs)",
     "assert all(len(run['points']) == 4 for run in runs)"),
    ('count = 128 * tokens', 'count = 4 * tokens'),
    ('equal_token_observations=256', 'equal_token_observations=8'),
])


def build():
    p = load(H / 'window-plan.json')
    want = (H / 'window-plan.sha256').read_text().strip()
    assert sha(H / 'window-plan.json') == want
    assert load(H / 'actual-window-driver-result.json')['actual_child_exit_code'] == 0
    v, replay = load(H / 'verification.json'), load(H / 'independent-exact-CPU-replay.json')
    assert v['passed'] and v['external_passed'] and replay['passed']
    assert replay['saved_review_exactly_reproduced'] and not replay['frozen_reviewer_changed']
    external = load(H / 'external-check.json')
    assert external['passed'] and len(external['scans']) == 2 and external['ports_free'] == {}
    run = H / p['label']
    strong, release = load(run / 'strong-closure.json'), load(run / 'release.json')
    assert strong['passed'] and release['passed']
    assert strong['plan_sha256'] == release['plan_sha256'] == want
    assert sha(run / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
    assert sha(run / 'release.json') == v['release_sha256']
    assert len(strong['artifact_hashes']) == v['artifact_hashes_verified']
    for name, digest in strong['artifact_hashes'].items():
        path = R / p['local_inputs'][name] if name in ('qwen-control', 'qwen-candidate') else run / name
        assert sha(path) == digest, name
    for key in ['source_sha256', 'analysis_source_sha256']:
        for name, digest in p[key].items():
            assert sha(R / name) == digest, name
    assert p['leases'] == [] and p['lease_policy'] == 'owner-waived-five-fds'
    assert not p['same_binary'] and not p['same_executable_path']
    assert p['control_binary_sha256'] != p['candidate_binary_sha256']
    assert p['candidate_is_normal_default'] and p['fixed_surface_environment_by_arm'] == {'OFF': None, 'ON': None}
    review = load(run / 'independent-review.json')
    for key in ['passed', 'actual_automatic_fixed_surface_launches_verified',
                'unchanged_other_dispatch_geometry_verified', 'loaded_selected_whole_images_verified',
                'all_physical_prefixes_and_full_native_outputs_checked']:
        assert review[key], key
    assert review['actual_original_model_frontiers'] == 26 and review['measured_frontiers'] == 16
    assert review['predeclared_warmup_frontiers'] == 8 and review['diagnostic_frontiers'] == 2
    assert review['excluded_samples'] == 0
    rows, samples = throughput(review)
    for row in rows:
        del row['OFF_carry_selected'], row['ON_carry_selected']
        row.update(control_R420=True, candidate_normal_R467=True)
    for sample in samples:
        sample['normal_R467_candidate'] = sample.pop('carry_arm')
    totals = aggregate(review)
    for phase, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
        measured = [x for x in review['runs'] if x['performance_assessed']]
        for candidate, role in [(False, 'control_tps'), (True, 'candidate_tps')]:
            durations = [point[key] for x in measured if x['candidate'] is candidate for point in x['points']]
            assert len(durations) == 8
            assert math.isclose(totals[phase][role], 8 * tokens * 1e9 / sum(durations), rel_tol=1e-14)
    profiles, launches, deltas = [], [], []
    assert len(review['profiles']) == 2 and len(review['profile_ledgers']) == 1
    reader = module('frozen_normal_HC_profile_reader', H / 'profile-review.py')
    for profile in review['profiles']:
        assert profile['depth'] == 8192 and profile['target_calls'] == 384
        assert len(profile['chunks']) == 4
        for chunk in profile['chunks']:
            assert chunk['target_calls'] == 96 and chunk['fixed_surface_selected'] is profile['candidate']
            launches.append(dict(case=profile['case'], candidate=profile['candidate'],
                frontier=chunk['frontier'], native_calls=chunk['native_hc_calls'],
                fixed_calls=chunk['fixed_hc_calls'], complete_HC_ns=chunk['target_ns'],
                normalized_geometry_sha256=hashlib.sha256(json.dumps(chunk['normalized_all_kernel_geometry'], separators=(',', ':')).encode()).hexdigest()))
        sources = p['loaded_image_sources_by_arm']['ON' if profile['candidate'] else 'OFF']
        assert profile['policy']['required_module_sources'] == sources
        for phase in ['prefill', 'decode']:
            profiles.append(dict(case=profile['case'], candidate=profile['candidate'],
                depth=profile['depth'], phase=phase, **profile[phase]))
    ledger = review['profile_ledgers'][0]
    assert ledger == reader.compare_profiles(*review['profiles'])
    assert ledger['complete_operator'] and ledger['closure_residual_ns'] == 0
    for category, key in [('kernel', 'kernel_delta_ns'), ('interval', 'interval_deltas_ns')]:
        for name, value in ledger[key].items():
            deltas.append(dict(depth=8192, category=category, entry=name, delta_ns=value))
    observations = [value for path in run.glob('*.observations.json') for value in load(path)]
    cpu = [value / 1000 for o in observations for key, value in o['sensors'].items()
           if key.startswith('k10temp/temp') and key.endswith('_input')]
    gpu = [value / 1000 for o in observations for key, value in o['sensors'].items()
           if key.startswith('amdgpu/temp') and key.endswith('_input')]
    assert cpu and gpu and all(-40 < value <= 100 for value in cpu)
    summary = dict(cells=4, full_curve_equal_token=totals,
        PP_positive_cells=sum(row['PP_delta_percent'] > 0 for row in rows),
        PP_negative_cells=sum(row['PP_delta_percent'] < 0 for row in rows),
        PP_both_pairs_positive=sum(row['PP_positive_pairs'] == 2 for row in rows),
        CPU_peak_C=max(cpu), GPU_peak_C=max(gpu))
    stem = 'HC-FIXED-SURFACE-NORMAL8K-R468'
    report = D / (stem + '.md')
    assert not report.exists(), 'Preserve published result'
    outputs = [base.write_csv(D / (stem + suffix + '.csv'), data) for suffix, data in [
        ('', rows), ('-SAMPLES', samples), ('-LAUNCHES', launches), ('-PROFILES', profiles), ('-PROFILE-DELTAS', deltas)]]
    lines = ['<!-- SPDX-License-Identifier: MIT -->', '# Normal shared HC delivery: R420 versus R467 — R468', '',
        'Actual distinct normal executables, with no fixed-HC override in either arm.',
        'Canonical shared-core corpus walk: C1 AR/noMTP, PP2048/chunk2048/TG128,',
        'physical 2K/4K/6K/8K, capacity262273/YaRN2, RAM0/liveOFF/SSD0.',
        'PP measures each new2048-token suffix. Temporary prefix capture/restore',
        'remains outside PP/TG and inside the saved original total/counters.',
        'Two process warmups precede four measured ABBA walks. Two diagnostic',
        'full-prefix traces are separate from throughput. Every sample is retained.', '',
        '| Context | R420 PP | R467 PP | PP delta | R420 AR | R467 AR | AR delta | PP positive pairs |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| {context} | {OFF_PP_tps:.3f} | {ON_PP_tps:.3f} | {PP_delta_percent:+.4f}% | {OFF_AR_tps:.3f} | {ON_AR_tps:.3f} | {AR_delta_percent:+.4f}% | {PP_positive_pairs}/2 |'.format(**row))
    for phase in ['PP', 'AR']:
        t = totals[phase]
        lines.extend(['', f"Equal-token {phase}: {t['control_tps']:.6f} to {t['candidate_tps']:.6f} tok/s ({t['delta_percent']:+.6f}%).",
            f"Paired changes: {t['paired_delta_percent'][0]:+.6f}% / {t['paired_delta_percent'][1]:+.6f}%."])
    interval = ledger['interval_deltas_ns']
    target = ledger['kernel_delta_ns']['HC complete down/SiLU/F32+half']
    lines.extend(['', '## Separate 8K cumulative-prefill diagnostic', '',
        '| HC delta ms | Other kernels delta ms | Overlap delta ms | Gap delta ms | Span delta ms | Closure ns |',
        '|---:|---:|---:|---:|---:|---:|',
        f"| {target/1e6:+.6f} | {(interval['kernel_ns']-target)/1e6:+.6f} | {interval['overlap_ns']/1e6:+.6f} | {interval['gap_ns']/1e6:+.6f} | {interval['span_ns']/1e6:+.6f} | 0 |", '',
        'The signed ledger closes span=HC+other-overlap+gap. No profiler time is',
        'subtracted from measured model timings. These are not sustained AR profiles.',
        'Actual selected whole-HC images, all96calls per chunk and unchanged other',
        'launch geometry pass. All26frontiers and24full unprofiled128-ID vectors pass.',
        'Retained-route parity does not establish original-F32 fidelity or task quality.', '',
        f"All{v['artifact_hashes_verified']}collected hashes, exact frozen-review replay and two external retirement scans pass.",
        f"CPU/GPU peaks {max(cpu):.3f}/{max(gpu):.3f}C. Strong `{v['strong_sha256']}`; release `{v['release_sha256']}`.",
        'Leases=[]/owner-waived-five-fds; no waived lock was operated. Ports were',
        'not configured or checked in this CLI-only window. No model mutation,',
        'new quantization/activation narrowing, MTP resumption or future grant.',
        'Publishing this result does not itself change the selected normal build.',
        'The retained full256K HC comparison and sustained-AR assessment remain',
        'R463/R466; this short check does not claim a new normal256Kcurve.'])
    report.write_text('\n'.join(lines) + '\n')
    outputs.append(report)
    result = dict(schema='synapse-lie.hc-fixed-surface-normal8k-result.v1', passed=True,
        at=datetime.datetime.now(datetime.timezone.utc).isoformat(), label=p['label'],
        plan_sha256=want, source_commit=p['source_commit'], verification=v,
        points=review['points'], summary=summary, all_samples_retained=True,
        actual_frontiers=26, measured_frontiers=16, warmup_frontiers=8,
        diagnostic_frontiers=2, full_unprofiled_output_vectors=24,
        actual_automatic_fixed_surface_launches_verified=True,
        unchanged_other_dispatch_geometry_verified=True, exact_saved_review_reproduced=True,
        same_binary=False, same_executable_path=False,
        control_binary_sha256=p['control_binary_sha256'], candidate_binary_sha256=p['candidate_binary_sha256'],
        normal_selected_build_changed=False, delivery_decision_pending=True,
        additional_weight_quantization=False, additional_activation_narrowing=False,
        original_precision_gate_open=True, task_quality_assessed=False,
        MTP_optimization_paused=True, broader_targets_open=True,
        leases=[], lease_policy=p['lease_policy'], future_grant=False,
        report=str(report.relative_to(R)),
        published_sha256={str(path.relative_to(R)): sha(path) for path in outputs},
        reused_publication_sha256={str(path.relative_to(R)): sha(path) for path in [OLD407, OLD421]},
        arithmetic_changes='Only four-cell count assertions and equal-token observation count; PP2048/TG128 arithmetic unchanged.',
        publisher_sha256=sha(Path(__file__)))
    out = R / 'docs/development/validation/qwen-hc-fixed-surface-normal8k-2026-10-27.json'
    assert not out.exists(), 'Preserve published receipt'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, points=review['points'], summary=summary), indent=2))


if __name__ == '__main__':
    build()
