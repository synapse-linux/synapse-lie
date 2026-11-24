# SPDX-License-Identifier: MIT
"""Publish full four-query indexer model evidence only after exact review/replay and retirement."""
import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


# Reuse the already checked equal-token arithmetic. Do not fork rate formulas.
prior = H.parent / 'r407-indexer-carry-normal256k'
prior_plan = load(prior / 'window-plan.json')
prior_pub = prior / 'publish-result.py'
assert sha(prior_pub) == prior_plan['scope_source_sha256'][str(prior_pub.relative_to(R))]
base = module('retained_R407_publication', prior_pub)


def throughput_tables(review):
    rows, samples = base.throughput_tables(review)
    for row in rows:
        del row['OFF_carry_selected'], row['ON_carry_selected']
        row.update(OFF_queries_per_group=2 if row['context']>=8192 else 1, ON_queries_per_group=4 if row['context']>=8192 else 1)
    for sample in samples:
        sample['four_query_candidate'] = sample.pop('carry_arm')
        assert math.isclose(sample['PP_tps'], 2048e9 / sample['prefill_ns'], rel_tol=1e-14)
        assert math.isclose(sample['AR_tps'], 128e9 / sample['decode_ns'], rel_tol=1e-14)
    return rows, samples


def aggregate(review):
    runs = [run for run in review['runs'] if run['performance_assessed']]
    assert len(runs) == 4 and [x['candidate'] for x in runs] == [False, True, True, False]
    assert all(len(run['points']) == 128 for run in runs)
    result = {}
    for label, field, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
        durations = [sum(point[field] for point in run['points']) for run in runs]
        assert all(type(value) is int and value > 0 for value in durations)
        count = 128 * tokens
        control = 2 * count * 1e9 / (durations[0] + durations[3])
        candidate = 2 * count * 1e9 / (durations[1] + durations[2])
        result[label] = dict(control_tps=control, candidate_tps=candidate,
            delta_percent=(candidate / control - 1) * 100,
            paired_delta_percent=[(durations[a] / durations[b] - 1) * 100
                                  for a, b in [(0, 1), (3, 2)]],
            equal_token_observations=256, tokens_per_observation=tokens)
    return result


def profile_tables(review, plan):
    chunks, totals, deltas = [], [], []
    profiles = review['profiles']
    assert len(profiles) == 6 and len(review['profile_ledgers']) == 3
    assert [p['depth'] for p in profiles] == [8192,8192,16384,16384,262144,262144]
    assert [p['candidate'] for p in profiles] == [False,True]*3
    for p in profiles:
        mark_calls = 48*(p['depth']//2048-1)
        reuse_calls = 48*(p['depth']//2048-3)
        assert p['target_calls'] == 2*mark_calls
        assert p['native_score_calls'] == 96
        assert p['two_query_score_calls'] == (0 if p['candidate'] else reuse_calls)
        assert p['four_query_score_calls'] == (reuse_calls if p['candidate'] else 0)
        assert p['carry_score_calls'] == reuse_calls
        assert p['native_mark_calls'] == mark_calls
        durations = p['target_durations_ns']
        arm_score = plan['candidate_score'] if p['candidate'] else plan['control_score']
        assert set(durations) == {plan['native_score'],arm_score,plan['native_mark']}
        assert sum(durations.values()) == p['target_ns']
        assert sum(c['target_ns'] for c in p['chunks']) == p['target_ns']
        assert sum(c['two_query_calls'] for c in p['chunks']) == p['two_query_score_calls']
        assert sum(c['four_query_calls'] for c in p['chunks']) == p['four_query_score_calls']
        for c in p['chunks']:
            selected = c['frontier'] >= 8192
            calls = 0 if c['frontier']==2048 else 48
            assert c['carry_selected'] is selected and c['mark_calls'] == calls
            assert c['native_calls'] == (0 if selected else calls)
            assert c['two_query_calls'] == (calls if selected and not p['candidate'] else 0)
            assert c['four_query_calls'] == (calls if selected and p['candidate'] else 0)
            chunks.append(dict(case=p['case'],profile_depth=p['depth'],frontier=c['frontier'],
                four_query_candidate=p['candidate'],queries_per_group=(4 if p['candidate'] else 2) if selected else 1,
                native_score_calls=c['native_calls'],two_query_calls=c['two_query_calls'],
                four_query_calls=c['four_query_calls'],mark_calls=c['mark_calls'],
                complete_score_mark_ns=c['target_ns'],
                normalized_target_geometry_sha256=hashlib.sha256(json.dumps(c['target_geometry'],separators=(',',':')).encode()).hexdigest(),
                normalized_all_kernel_geometry_sha256=hashlib.sha256(json.dumps(c['normalized_all_kernel_geometry'],separators=(',',':')).encode()).hexdigest()))
        totals.append(dict(case=p['case'],depth=p['depth'],four_query_candidate=p['candidate'],
            complete_score_mark_ns=p['target_ns'],complete_score_mark_calls=p['target_calls'],
            native_score_calls=p['native_score_calls'],two_query_calls=p['two_query_score_calls'],
            four_query_calls=p['four_query_score_calls'],mark_calls=p['native_mark_calls'],
            native_score_ns=durations.get(plan['native_score'],0),
            two_query_score_ns=durations.get(plan['control_score'],0),
            four_query_score_ns=durations.get(plan['candidate_score'],0),
            native_mark_ns=durations.get(plan['native_mark'],0),**p['prefill']))
    assert len(chunks) == 280
    profile = module('frozen_four_query_profile_analysis',H/'profile-review.py')
    for index,ledger in zip((0,2,4),review['profile_ledgers'],strict=True):
        assert ledger == profile.compare_profiles(profiles[index],profiles[index+1])
        assert ledger['complete_operator'] and ledger['closure_residual_ns']==0
        for name,value in ledger['kernel_delta_ns'].items():
            deltas.append(dict(depth=ledger['depth'],entry=name,delta_ns=value))
        for name,value in ledger['interval_deltas_ns'].items():
            deltas.append(dict(depth=ledger['depth'],entry=name,delta_ns=value))
        deltas.append(dict(depth=ledger['depth'],entry='closure_residual_ns',delta_ns=0))
    return chunks,totals,deltas


def build():
    p = load(H / 'window-plan.json')
    want = (H / 'window-plan.sha256').read_text().strip()
    assert sha(H / 'window-plan.json') == want and p['predecessor_R419_closed_verified']
    method = load(H / 'publication-method.json')
    assert method['passed'] and not method['GPU_used'] and method['saved_R407_rate_cells_exact'] == 128
    assert load(H / 'publication-thermal/result.json')['exit_code'] == 0
    for name, digest in method['source_sha256'].items():
        assert sha(H / name) == digest, name
    assert method['reused_R407_arithmetic_source_sha256'] == sha(prior_pub)
    assert not p['method_only_draft'] and p['candidate_requires_no_hc_override']
    assert p['carry_environment'] is None and p['control_carry_environment'] is None
    run = H / p['label']
    verified, replay = load(H / 'verification.json'), load(H / 'independent-exact-CPU-replay.json')
    assert verified['passed'] and verified['external_passed'] and replay['passed']
    assert replay['saved_review_exactly_reproduced'] and not replay['frozen_reviewer_changed']
    assert load(H / 'actual-window-driver-result.json')['actual_child_exit_code'] == 0
    external = load(H / 'external-check.json')
    assert external['passed'] and len(external['scans']) == 2
    strong, release = load(run / 'strong-closure.json'), load(run / 'release.json')
    assert strong['passed'] and release['passed']
    assert sha(run / 'strong-closure.json') == verified['strong_sha256']
    assert sha(run / 'release.json') == verified['release_sha256']
    assert release['strong_closure_sha256'] == verified['strong_sha256']
    assert strong['plan_sha256'] == release['plan_sha256'] == want
    for name, digest in strong['artifact_hashes'].items():
        path = R / p['local_inputs'][name] if name in ('qwen-control', 'qwen-candidate') else run / name
        assert sha(path) == digest, name
    for name, digest in p['scope_source_sha256'].items():
        assert sha(R / name) == digest, name
    review = load(run / 'independent-review.json')
    assert review['passed'] and review['actual_four_query_indexer_launches_verified']
    assert review['unchanged_native_mark_verified'] and review['unchanged_other_dispatch_geometry_verified']
    assert review['qualified_IQ2_context_policy_preserved'] and review['loaded_selected_whole_images_verified']
    assert review['actual_original_model_frontiers'] == 774 and review['measured_frontiers'] == 512
    assert review['predeclared_warmup_frontiers'] == 256 and review['diagnostic_frontiers'] == 6
    assert review['normal_automatic_launch_verified'] and review['excluded_samples'] == 0
    rows, samples = throughput_tables(review)
    chunks, profiles, deltas = profile_tables(review, p)
    measured = [x for x in review['runs'] if x['performance_assessed']]
    observations = [x for file in run.glob('*.observations.json') for x in load(file)]
    cpu = [value / 1000 for x in observations for key, value in x['sensors'].items()
           if key.startswith('k10temp/temp') and key.endswith('_input')]
    gpu = [value / 1000 for x in observations for key, value in x['sensors'].items()
           if key.startswith('amdgpu/temp') and key.endswith('_input')]
    assert cpu and gpu and all(-40 < value < 100 for value in cpu)
    summary = dict(cells=128, PP_positive_cells=sum(x['PP_delta_percent'] > 0 for x in rows),
        PP_negative_cells=sum(x['PP_delta_percent'] < 0 for x in rows),
        PP_tied_cells=sum(x['PP_delta_percent'] == 0 for x in rows),
        PP_both_pairs_positive=sum(x['PP_positive_pairs'] == 2 for x in rows),
        PP_both_pairs_negative=sum(all(measured[b]['points'][i]['prefill_ns'] > measured[a]['points'][i]['prefill_ns']
                                    for a, b in [(0, 1), (3, 2)]) for i in range(128)),
        PP_delta_range=[min(x['PP_delta_percent'] for x in rows), max(x['PP_delta_percent'] for x in rows)],
        AR_guard_delta_range=[min(x['AR_delta_percent'] for x in rows), max(x['AR_delta_percent'] for x in rows)],
        CPU_peak_C=max(cpu), GPU_peak_C=max(gpu), full_curve_equal_token=aggregate(review),
        minimum_memory_available_kib=min(x['memory_available_kib'] for x in observations if 'memory_available_kib' in x))
    directory = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    stem = 'INDEXER-QUERY-REUSE4-MODEL256K'
    report = directory / (stem + '.md')
    assert not report.exists(), 'Preserve an already published result'
    files = [base.write_csv(directory / (stem + suffix + '.csv'), data) for suffix, data in
             [('', rows), ('-SAMPLES', samples), ('-LAUNCHES', chunks), ('-PROFILES', profiles), ('-PROFILE-DELTAS', deltas)]]
    lines = ['<!-- SPDX-License-Identifier: MIT -->', '# Shared four-query indexer through 256K — R421', '',
        'R406 normal two-query control versus R420 normal four-query candidate; no overrides.',
        'Only indexer query reuse changes. Both arms retain native HC and the same early IQ2/',
        'native-late policy; two/four-query reuse applies from8K. No new precision reduction.', '',
        'C1 AR/noMTP, PP2048/chunk2048/TG128, capacity262273/YaRN2, RAM0/liveOFF/SSD0.',
        'The temporary-checkpoint protocol is unchanged; capture/restore stay outside',
        'suffix PP/TG and are retained in total/counters. Two full process warmups',
        'precede four full ABBA walks. Six diagnostic traces are excluded from rates.',
        'All774 frontiers and768 full output vectors pass retained-route parity.',
        'This does not establish original-F32 fidelity or task quality.', '',
        '| Context | Control PP | Candidate PP | PP delta | Control AR | Candidate AR | AR delta | Positive PP pairs |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| {context} | {OFF_PP_tps:.3f} | {ON_PP_tps:.3f} | {PP_delta_percent:+.4f}% | {OFF_AR_tps:.3f} | {ON_AR_tps:.3f} | {AR_delta_percent:+.4f}% | {PP_positive_pairs}/2 |'.format(**row))
    pp = summary['full_curve_equal_token']['PP']
    lines.extend(['', f"Full-curve equal-token PP: {pp['control_tps']:.3f} to {pp['candidate_tps']:.3f} ({pp['delta_percent']:+.4f}%).",
        f"Paired PP changes: {pp['paired_delta_percent'][0]:+.4f}% / {pp['paired_delta_percent'][1]:+.4f}%.",
        f"Positive/negative/tied cells: {summary['PP_positive_cells']}/{summary['PP_negative_cells']}/{summary['PP_tied_cells']}.",
        f"Both pairs favor candidate in {summary['PP_both_pairs_positive']} cells and control in {summary['PP_both_pairs_negative']} cells.",
        'All warm/slow samples, ranges and signed differences are retained. Decode',
        'dispatch is unchanged: its movement is a guard, not an isolated decode gain.',
        'No fitted cutoff, small-gain veto or automatic promotion follows publication.', '',
        'All48 sparse score/mark pairs per chunk select the expected functions and exact loaded module.',
        'All unrelated counts/geometry, native mark and HC/IQ2 routes remain identical.',
        'Each signed profile ledger closes kernel delta minus overlap plus gap to span:', '',
        '| Depth | Score+mark delta ms | Other kernels delta ms | Overlap delta ms | Gap delta ms | Span delta ms |',
        '|---:|---:|---:|---:|---:|---:|'])
    for ledger in review['profile_ledgers']:
        target = ledger['kernel_delta_ns']['Indexer complete score+mark']
        v = ledger['interval_deltas_ns']
        lines.append(f"| {ledger['depth']} | {target/1e6:+.6f} | {(v['kernel_ns']-target)/1e6:+.6f} | {v['overlap_ns']/1e6:+.6f} | {v['gap_ns']/1e6:+.6f} | {v['span_ns']/1e6:+.6f} |")
    lines.extend(['', f"Plan `{want}`; source `{p['source_commit']}`.",
        f"Strong `{verified['strong_sha256']}`; release `{verified['release_sha256']}`.",
        f"All{verified['artifact_hashes_verified']} hashes, unchanged frozen CPU replay and two external scans pass.",
        f"CPU/GPU peaks {max(cpu):.3f}/{max(gpu):.3f}C. Leases=[]/owner-waived-five-fds.",
        'No waived-lock operation, model hash/copy/mutation, remote build/install/tuning,',
        'MTP resumption, foreign cleanup, service deployment or future-grant claim.',
        'Model selection awaits the explicit delivery decision. Original precision,',
        'task quality, serving/concurrency and2300PP/37AR remain open.', '',
        '[Source and closure receipt](../../../../../development/validation/qwen-indexer-query-reuse4-model256k-2026-10-26.json).'])
    report.write_text('\n'.join(lines) + '\n')
    files.append(report)
    result = dict(schema='synapse-lie.qwen-indexer-query-reuse4-model256k-result.v1', passed=True,
        at=datetime.datetime.now(datetime.timezone.utc).isoformat(), label=p['label'], plan_sha256=want,
        source_commit=p['source_commit'], same_binary=False, same_executable_path=False,
        HC_override=None, indexer_override=None, actual_four_query_launches_verified=True, unchanged_other_geometry_verified=True,
        normal_selected_build_changed=False, delivery_decision_pending=True,
        actual_frontiers=774, measured_frontiers=512, warmup_frontiers=256, diagnostic_frontiers=6,
        model_processes=12, unprofiled_full128_output_vectors=768, all_warm_slow_samples_retained=True,
        minimum_gain_cutoff=False, additional_weight_quantization=False, additional_activation_narrowing=False,
        qualified_IQ2_context_policy_preserved=True, unchanged_indexer_selection_envelope=True, unchanged_native_mark=True,
        loaded_images_verified=True, points=review['points'], summary=summary,
        strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
        artifact_hashes_verified=verified['artifact_hashes_verified'], exact_frozen_CPU_replay=True,
        external_passed=True, external_scans=2, leases=[], lease_policy=p['lease_policy'],
        future_grant=False, MTP_optimization_paused=True, task_quality_assessed=False,
        original_precision_gate_open=True, broader_targets_open=True,
        predecessor_decision_receipt=p['predecessor_decision_receipt'],
        base_preparation_receipt=p['base_preparation_receipt'], base_acceptance_receipt=p['base_acceptance_receipt'],
        admission=load(run / 'admission.json'), release_at=release['released_at'],
        owned_identities_retired=len(strong['owned_identities']), report=str(report.relative_to(R)),
        evidence=str(H.relative_to(R)), published_sha256={str(f.relative_to(R)): sha(f) for f in files},
        verification_sha256=sha(H / 'verification.json'), replay_sha256=sha(H / 'independent-exact-CPU-replay.json'),
        source_sha256=p['current_source_sha256'], scope_source_sha256=p['scope_source_sha256'],
        publication_source_sha256=sha(Path(__file__)), reused_arithmetic_source_sha256=sha(prior_pub),
        binary=dict(path=p['local_inputs']['qwen-candidate'], sha256=p['candidate_binary_sha256']))
    (R / 'docs/development/validation/qwen-indexer-query-reuse4-model256k-2026-10-26.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, summary=summary, delivery_decision_pending=True)), flush=True)


if __name__ == '__main__':
    build()
