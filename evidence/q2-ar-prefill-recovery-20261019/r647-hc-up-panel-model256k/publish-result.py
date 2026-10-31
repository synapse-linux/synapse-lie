# SPDX-License-Identifier: MIT
"""Publish the complete closed comparison; no decision from selected cells."""
import csv
import hashlib
import json
import math
import shutil
from fractions import Fraction
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
STEM = 'HC-UP-PANEL-MODEL256K-R647'
CASES = ('control-warmup', 'candidate-warmup', 'control-a', 'candidate-a', 'candidate-b', 'control-b')
METRICS = (('PP', 2048, 'prefill_ns'), ('AR', 128, 'decode_ns'))
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def equal(a, b):
    assert type(a) in (int, float) and math.isfinite(a)
    assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-10)


def check_metrics(result, rows):
    depths = list(range(2048, 262145, 2048))
    assert len(rows) == 768
    assert [x['context'] for x in result['points']] == depths
    assert [x['context'] for x in result['context_orders']] == depths
    assert list(result['walk_aggregates']) == list(CASES)
    assert [x['order'] for x in result['pairs']] == ['AB', 'BA']
    groups = {}
    for case in CASES:
        data = [x for x in rows if x['case'] == case]
        assert [int(x['context']) for x in data] == depths
        for row in data:
            assert row['arm'] == ('candidate' if case.startswith('candidate') else 'control')
            assert row['warmup'] == str(case.endswith('warmup'))
            assert row['measured'] == str(not case.endswith('warmup'))
            for metric, tokens, field in METRICS:
                assert row[field].isascii() and row[field].isdecimal() and int(row[field]) > 0
                equal(float(row[metric]), float(Fraction(tokens * 10**9, int(row[field]))))
        groups[case] = data
        for metric, tokens, field in METRICS:
            equal(result['walk_aggregates'][case][metric],
                  float(Fraction(len(data) * tokens * 10**9, sum(int(x[field]) for x in data))))
    assert sum(map(len, groups.values())) == len(rows)
    for arm in ('control', 'candidate'):
        data = groups[arm + '-a'] + groups[arm + '-b']
        for metric, tokens, field in METRICS:
            equal(result['aggregate'][arm][metric],
                  float(Fraction(len(data) * tokens * 10**9, sum(int(x[field]) for x in data))))
    for metric, _, _ in METRICS:
        equal(result['aggregate'][metric + '_delta_percent'],
              (result['aggregate']['candidate'][metric] / result['aggregate']['control'][metric] - 1) * 100)
        for i, suffix in enumerate(('a', 'b')):
            equal(result['pairs'][i][metric + '_delta_percent'],
                  (result['walk_aggregates']['candidate-' + suffix][metric] /
                   result['walk_aggregates']['control-' + suffix][metric] - 1) * 100)
    for i, point in enumerate(result['points']):
        for metric, tokens, field in METRICS:
            for arm in ('control', 'candidate'):
                total = sum(int(groups[arm + '-' + suffix][i][field]) for suffix in ('a', 'b'))
                equal(point[arm][metric], float(Fraction(2 * tokens * 10**9, total)))
            equal(point[metric + '_delta_percent'], (point['candidate'][metric] / point['control'][metric] - 1) * 100)
            for suffix, order in [('a', 'AB'), ('b', 'BA')]:
                a = int(groups['control-' + suffix][i][field])
                b = int(groups['candidate-' + suffix][i][field])
                equal(result['context_orders'][i][order][metric + '_delta_percent'], (a / b - 1) * 100)


def main():
    x = read(H / 'result.json')
    p = read(H / 'window-plan.json')
    r = H / p['label']
    v = read(H / 'verification.json')
    replay = read(H / 'independent-exact-CPU-replay.json')
    external = read(H / 'external-check.json')
    driver = read(H / 'actual-window-driver-result.json')
    decision = read(H / 'decision.json')
    strong = read(r / 'strong-closure.json')
    release = read(r / 'release.json')
    review = read(r / 'independent-review.json')
    assert all(z['passed'] for z in (x, v, replay, external, strong, release, review))
    assert replay['saved_review_exactly_reproduced'] and replay['saved_artifact_hashes_reverified_after_replay']
    assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
    assert x['plan_sha256'] == sha(H / 'window-plan.json')
    assert x['strong_sha256'] == v['strong_sha256'] == sha(r / 'strong-closure.json')
    assert x['release_sha256'] == external['release_sha256'] == sha(r / 'release.json')
    assert release['strong_closure_sha256'] == x['strong_sha256'] and not release['future_grant']
    assert strong['independent_review_exit_code'] == 0
    assert strong['commands'] == [dict(case=n, index=i, actual_exit_code=0) for i, n in enumerate(p['cases'])]
    assert len(strong['artifact_hashes']) == x['artifact_hashes_verified'] == v['artifact_hashes_verified']
    assert len(external['scans']) == 2 and all(not z['kfd'] and not z['owned_pids'] and not any(z['groups'].values()) for z in external['scans'])
    assert decision['result_sha256'] == sha(H / 'result.json')
    assert decision['normal_default_changed'] is False and decision['minimum_gain_floor'] is None
    assert type(decision['retain_for_normal_delivery']) is bool
    assert decision['context_cutoff_fitted'] is False and decision['AR_causal_gain_claimed'] is False
    assert isinstance(decision['assessment'], str) and decision['assessment'].strip()
    assert isinstance(decision['next_action'], str) and decision['next_action'].strip()
    for name, wanted in strong['artifact_hashes'].items():
        assert sha(R / p['local_inputs'][name] if name == 'qwen-bench' else r / name) == wanted, name
    for field in ('source_sha256', 'analysis_source_sha256'):
        for name, wanted in p[field].items():
            assert sha(R / name) == wanted, name
    interim = read(H / 'profile-comparison-summary.json')
    assert interim['passed'] and interim['final_strong_inventory_pending']
    assert interim['unprofiled_model_performance_assessed'] is False
    for name, wanted in interim['input_sha256'].items():
        assert strong['artifact_hashes'][name] == wanted, name
    assert interim['ledger'] == review['profile_ledgers'][0]
    assert not x['normal_default_changed'] and x['MTP_paused'] and p['binary_or_kernel_rebuilt'] is False
    assert x['selected_build'] == 'build/q2-ssm-lds-layout-normal-r627'
    with (H / 'samples.csv').open() as stream:
        samples = list(csv.DictReader(stream))
    check_metrics(x, samples)
    a = x['aggregate']
    orders = x['context_orders']
    lines = ['<!-- SPDX-License-Identifier: MIT -->', '# R647: original-Q2 HC panel model comparison, 2K–256K', '',
        'All eight actual original-model commands, frozen independent review, driver,',
        f"{x['artifact_hashes_verified']} artifact hashes, exact unchanged saved CPU replay and two external scans pass.",
        'The exact R646 executable/core/three qualified GPU images are reused. No',
        'kernel/core rebuild, precision narrowing, requantization or model-file change.', '',
        f"PP {a['control']['PP']:.6f} to {a['candidate']['PP']:.6f} tok/s ({a['PP_delta_percent']:+.6f}%).",
        f"AB {x['pairs'][0]['PP_delta_percent']:+.6f}%, BA {x['pairs'][1]['PP_delta_percent']:+.6f}%.",
        f"Ordinary AR {a['control']['AR']:.6f} to {a['candidate']['AR']:.6f} tok/s ({a['AR_delta_percent']:+.6f}%).",
        'AR is an unchanged-dispatch guard, not an isolated decode optimization.', '',
        decision['assessment'], '', 'Next action: ' + decision['next_action'],
        'Normal R627 remains selected; MTP optimization paused. No task-quality claim.', '',
        '## Fixed protocol and every context', '',
        'Same executable/path; only prepared-native versus panel. C1 AR/noMTP,',
        'PP2048/chunk2048/TG128, exact physical corpus, capacity262273/Yarn2.',
        'RAM/live/SSD prefix caches off; existing automatic prefix snapshots restore',
        'the previous exact prefix. Snapshot capture/restore is retained separately',
        'and excluded from new-suffix PP/TG. Warmups are excluded from measured rates.',
        'Aggregates are token totals divided by summed phase times, not row means.', '',
        '| Context | Native PP | Panel PP | PP change | PP AB | PP BA | Native AR | Panel AR | AR change | AR AB | AR BA |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row, order in zip(x['points'], orders, strict=True):
        lines.append(f"| {row['context']} | {row['control']['PP']:.6f} | {row['candidate']['PP']:.6f} | {row['PP_delta_percent']:+.6f}% | {order['AB']['PP_delta_percent']:+.6f}% | {order['BA']['PP_delta_percent']:+.6f}% | {row['control']['AR']:.6f} | {row['candidate']['AR']:.6f} | {row['AR_delta_percent']:+.6f}% | {order['AB']['AR_delta_percent']:+.6f}% | {order['BA']['AR_delta_percent']:+.6f}% |")
    lines += ['', '## All walks and samples', '', '| Process | PP tok/s | AR tok/s | Role |', '|---|---:|---:|---|']
    for case, rates in x['walk_aggregates'].items():
        lines.append(f"| {case} | {rates['PP']:.6f} | {rates['AR']:.6f} | {'warmup, excluded' if case.endswith('warmup') else 'measured'} |")
    lines += ['', f'[All768 raw samples]({STEM}-SAMPLES.csv):256warmup,512measured,',
        'every original integer duration retained. All770 physical-prefix requests',
        'and complete outputs are checked:768full128-ID streams plus2profile outputs.',
        'No sample, context or order is removed or fitted to the result.', '',
        '## Actual preparation and launch proof', '',
        'Actual read-only GGUF metadata identifies96originalF16HC-up sources, each',
        'M10240/K320 and6553600bytes. Both arms prepare96lossless mirrors once/model:',
        '629145600additionalbytes(600MiB), keeping originals resident. Memory admission',
        'includes future sessions, scratch and reserve. No pack/allocation in forward.',
        '96format-eligible tensors differ from94selected consumers per2048chunk.',
        'Each trace proves96packs before first embedding and128chunks, each with',
        '46deferred+48normalized-view calls:12032native OFF or12032panel ON,zero',
        'opposite calls,zero target calls in ordinary decode. All three complete',
        'loaded images are byte-exact in both arms. Other launch geometry/counts',
        'and ordinary AR dispatch counts match; no complete module-inventory claim.', '',
        '| Case | Consumer | One-time allocation/pack/drain ms |', '|---|---|---:|']
    for row in x['one_time_model_preparation']:
        lines.append(f"| {row['case']} | {row['consumer']} | {row['preparation_ns']/1e6:.6f} |")
    lines += ['', 'This is model-load cost outside per-request PP/TG; it is not assumed free.', '',
        '## Separate diagnostic profile and exact timing closure', '',
        '| Scope | Native ms | Panel ms | Delta ms |', '|---|---:|---:|---:|']
    old, new = review['profiles']
    ledger = review['profile_ledgers'][0]
    for label, before, after in [('HC up/mix', old['target_ns'], new['target_ns']),
        ('All prefill kernels', old['prefill']['kernel_ns'], new['prefill']['kernel_ns']),
        ('Prefill span', old['prefill']['span_ns'], new['prefill']['span_ns']),
        ('GPU pack, once/model', old['GPU_pack_ns'], new['GPU_pack_ns'])]:
        lines.append(f'| {label} | {before/1e6:.6f} | {after/1e6:.6f} | {(after-before)/1e6:+.6f} |')
    assert sum(ledger['kernel_delta_ns'].values()) == ledger['interval_deltas_ns']['kernel_ns']
    assert ledger['closure_residual_ns'] == 0
    lines += ['', f"Every kernel delta sums to {ledger['interval_deltas_ns']['kernel_ns']/1e6:+.6f}ms;",
        f"gap delta {ledger['interval_deltas_ns']['gap_ns']/1e6:+.6f}ms and overlap delta {ledger['interval_deltas_ns']['overlap_ns']/1e6:+.6f}ms",
        f"close span delta {ledger['interval_deltas_ns']['span_ns']/1e6:+.6f}ms with zero residual.",
        'Profiles are diagnostic, not unprofiled throughput or proof of a hardware',
        'bandwidth/occupancy/cache/TLB cause. No tuning or hardware ceiling claim.', '',
        f"Observed maxima:CPU{x['observed_temperature_maxima_mC']['k10temp/temp1_input']/1000:.2f}C,GPU{x['observed_temperature_maxima_mC']['amdgpu/temp1_input']/1000:.2f}C.", '',
        '## Closure', '', f"Run`{p['label']}`,planSHA256`{x['plan_sha256']}`.",
        f"StrongSHA256`{v['strong_sha256']}`;releaseSHA256`{v['release_sha256']}`.",
        f"Release`{release['released_at']}`;driver{x['driver_elapsed_s']:.6f}s;all8commands/review/driver0.",
        'Two external scans prove ownedPID/start/groups absent,KFDempty,unchanged',
        'boot/model metadata and exact registry release. Scans precede CPUreplay;',
        'no later scan, port check, peer notice or waived operation is claimed.',
        'Owner-waivedleases=[]/ports=[];no job/reservation/futuregrant remains.',
        f"Lossless archive {v['collection_transport']['archive_bytes']}bytes,SHA256`{v['collection_transport']['archive_sha256']}`.",
        'Raw traces/images/archive remain local and remote;Git retains exact text.',
        'The initial CPU predecessor-lookup failure/source is preserved;the corrected',
        'verifier hashes the exact pinned binary intentionally omitted from transport.',
        'No failed model command is omitted. Overall2300PP/37ordinaryARgoal stays open.', '',
        f'[Bound result/evidence receipt](../../../../../development/validation/qwen-hc-up-panel-model256k-r647-2026-10-31.json).',
        f'[Frozen scope]({STEM}-PLAN.md).', '[Actual prior8K result](HC-UP-PANEL-MODEL8K-R646.md).', '']
    report = D / (STEM + '.md')
    report.write_text('\n'.join(lines))
    sample = D / (STEM + '-SAMPLES.csv')
    shutil.copyfile(H / 'samples.csv', sample)
    records = ['window-plan.json', 'result.json', 'verification.json', 'independent-exact-CPU-replay.json',
               'external-check.json', 'actual-window-driver-result.json', 'decision.json',
               'method-checks.json', 'freeze-checks.json', 'preparation-verification.json',
               'postprocess-CPU-controls.json', 'publication-CPU-controls.json',
               'profile-comparison-summary.json', 'profile-gates-observation.json']
    receipt = dict(schema='lie.qwen.hc-up-panel-model256k.r647.v1', passed=True,
        GPU_used=True, model_inference=True, quality_assessed=False, results=x, decision=decision,
        plan_sha256=x['plan_sha256'], source_sha256=p['source_sha256'], frozen_staged_sha256=p['staged_sha256'],
        evidence_sha256={str((H / n).relative_to(R)): sha(H / n) for n in records},
        postprocessors_sha256={str(f.relative_to(R)): sha(f) for f in [H / 'analyze-result.py', Path(__file__)]},
        report_sha256=sha(report), sample_csv_sha256=sha(sample), normal_default_changed=False,
        full256K_model_qualification_complete=True,
        normal_delivery_open=decision['retain_for_normal_delivery'],
        MTP_paused=True, future_grant=False, goal_complete=False)
    target = R / 'docs/development/validation/qwen-hc-up-panel-model256k-r647-2026-10-31.json'
    target.write_text(json.dumps(receipt, indent=2) + '\n')
    (H / 'publication.json').write_text(json.dumps(dict(passed=True,
        report=str(report.relative_to(R)), receipt=str(target.relative_to(R)),
        receipt_sha256=sha(target), all768samples_published=True), indent=2) + '\n')
    print(json.dumps(dict(passed=True, PP_delta_percent=a['PP_delta_percent'],
                         all128contexts_published=True, normal_default_changed=False)))


if __name__ == '__main__':
    main()
