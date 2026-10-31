# SPDX-License-Identifier: MIT
"""Publish the closed full-context comparison, retaining every sample and sign.

This postprocessor is not part of the frozen GPU workload. It requires the
completed collection, exact replay and a separately written evidence decision;
it does not promote a kernel or change the current selected build.
"""
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
STEM = 'ATTENTION-WAVE-MODEL256K-R641'
CASES = ('control-warmup', 'candidate-warmup', 'control-a',
         'candidate-a', 'candidate-b', 'control-b')
METRICS = (('PP', 2048, 'prefill_ns'), ('AR', 128, 'decode_ns'))


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def equal(actual, expected):
    assert type(actual) in (float, int) and math.isfinite(actual)
    assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10)


def check_metrics(result, rows):
    """Recompute all published rates from integer durations in the raw CSV."""
    depths = list(range(2048, 262145, 2048))
    assert len(rows) == 768
    assert [p['context'] for p in result['points']] == depths
    assert [p['context'] for p in result['context_orders']] == depths
    assert list(result['walk_aggregates']) == list(CASES)
    assert [p['order'] for p in result['pairs']] == ['AB', 'BA']
    grouped = {}
    for case in CASES:
        data = [r for r in rows if r['case'] == case]
        assert [int(r['context']) for r in data] == depths
        arm = 'candidate' if case.startswith('candidate') else 'control'
        warmup = case.endswith('warmup')
        for row in data:
            assert row['arm'] == arm
            assert row['warmup'] == str(warmup)
            assert row['measured'] == str(not warmup)
            for metric, tokens, field in METRICS:
                text = row[field]
                assert text.isascii() and text.isdecimal() and int(text) > 0
                equal(float(row[metric]), tokens * 1e9 / int(text))
        grouped[case] = data
        for metric, tokens, field in METRICS:
            equal(result['walk_aggregates'][case][metric],
                  len(data) * tokens * 1e9 / sum(int(r[field]) for r in data))
    assert sum(len(v) for v in grouped.values()) == len(rows)
    for arm in ('control', 'candidate'):
        data = grouped[arm + '-a'] + grouped[arm + '-b']
        for metric, tokens, field in METRICS:
            equal(result['aggregate'][arm][metric],
                  len(data) * tokens * 1e9 / sum(int(r[field]) for r in data))
    for metric, _, _ in METRICS:
        equal(result['aggregate'][metric + '_delta_percent'],
              (result['aggregate']['candidate'][metric] /
               result['aggregate']['control'][metric] - 1) * 100)
        for index, order in enumerate(('a', 'b')):
            equal(result['pairs'][index][metric + '_delta_percent'],
                  (result['walk_aggregates']['candidate-' + order][metric] /
                   result['walk_aggregates']['control-' + order][metric] - 1) * 100)
    for index, point in enumerate(result['points']):
        for metric, tokens, field in METRICS:
            for arm in ('control', 'candidate'):
                total = sum(int(grouped[arm + '-' + order][index][field])
                            for order in ('a', 'b'))
                equal(point[arm][metric], 2 * tokens * 1e9 / total)
            equal(point[metric + '_delta_percent'],
                  (point['candidate'][metric] / point['control'][metric] - 1) * 100)
            expected = result['context_orders'][index][metric + '_orders_delta_percent']
            assert len(expected) == 2
            for order_index, order in enumerate(('a', 'b')):
                control = int(grouped['control-' + order][index][field])
                candidate = int(grouped['candidate-' + order][index][field])
                equal(expected[order_index], (control / candidate - 1) * 100)


def main():
    result = read(H / 'result.json')
    plan = read(H / 'window-plan.json')
    root = H / plan['label']
    verification = read(H / 'verification.json')
    replay = read(H / 'independent-exact-CPU-replay.json')
    external = read(H / 'external-check.json')
    driver = read(H / 'actual-window-driver-result.json')
    strong = read(root / 'strong-closure.json')
    release = read(root / 'release.json')
    decision = read(H / 'decision.json')
    assert result['passed'] and verification['passed']
    assert replay['passed'] and replay['saved_review_exactly_reproduced']
    assert replay['saved_artifact_hashes_reverified_after_replay']
    assert driver['actual_child_exit_code'] == 0 and not driver['timeout']
    assert driver['error'] is None and strong['passed'] and release['passed']
    assert strong['independent_review_exit_code'] == 0
    assert strong['commands'] == [dict(case=name, index=i, actual_exit_code=0)
                                  for i, name in enumerate(plan['cases'])]
    assert result['plan_sha256'] == sha(H / 'window-plan.json')
    assert result['strong_sha256'] == verification['strong_sha256'] == sha(root / 'strong-closure.json')
    assert result['release_sha256'] == external['release_sha256'] == sha(root / 'release.json')
    assert release['strong_closure_sha256'] == result['strong_sha256']
    assert result['artifact_hashes_verified'] == len(strong['artifact_hashes'])
    assert external['passed'] and len(external['scans']) == 2
    assert all(not x['kfd'] and not x['owned_pids'] and not any(x['groups'].values())
               for x in external['scans'])
    assert result['selected_build'] == 'build/q2-ssm-lds-layout-normal-r627'
    assert not result['normal_default_changed'] and result['MTP_paused']
    assert decision['normal_default_changed'] is False
    assert decision['minimum_gain_floor'] is None
    assert decision['context_cutoff_fitted'] is False
    assert decision['AR_causal_gain_claimed'] is False
    assert isinstance(decision['assessment'], str) and decision['assessment'].strip()
    assert isinstance(decision['next_action'], str) and decision['next_action'].strip()
    for name, wanted in strong['artifact_hashes'].items():
        file = R / plan['local_inputs'][name] if name == 'qwen-bench' else root / name
        assert sha(file) == wanted, name
    early = read(H / 'profile-comparison-summary.json')
    assert early['passed'] and early['closure_residual_ns'] == 0
    for name, wanted in early['input_sha256'].items():
        assert strong['artifact_hashes'][name] == wanted, name
    for field in ('source_sha256', 'analysis_source_sha256'):
        for name, wanted in plan[field].items():
            assert sha(R / name) == wanted, name
    with (H / 'samples.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    check_metrics(result, rows)
    peaks = {}
    for file in root.glob('*.observations.json'):
        for observation in read(file):
            for name, value in observation.get('sensors', {}).items():
                if name.endswith('_input') and '/temp' in name and type(value) is int:
                    peaks[name] = max(peaks.get(name, value), value)
    assert peaks and peaks['k10temp/temp1_input'] < 100000
    ledger = result['diagnostic_profile_ledgers'][0]
    assert all(x['closure_residual_ns'] == 0 for x in result['diagnostic_profile_ledgers'])
    lines = [
        '<!-- SPDX-License-Identifier: MIT -->',
        '# R641: original-Q2 late-V attention full256K comparison', '',
        'Same binary/path OFF/ON, original read-only Qwen Q2, shared core corpus walk.',
        'C1 AR/noMTP, PP2048/chunk2048/TG128, all 128 contexts in steps of 2048.',
        'Capacity262273/Yarn2; RAM0/liveOFF/SSD0; existing auto temporary-prefix snapshots.',
        'Two separate diagnostic profiles, two full warmups, then four unprofiled ABBA walks.',
        'Every warmup and measured sample is retained. No precision narrowing or model repacking.', '',
        decision['assessment'], '', 'Next action: ' + decision['next_action'], '',
        'Normal R627 remains selected. MTP remains paused. No fitted cutoff or minimum gain floor.',
        'AR dispatch is unchanged; its differences are guards, not an isolated decode gain.', '',
        '## Complete measured rates and order differences', '',
        '| Context | Native PP | Wave staging PP | PP change | PP AB | PP BA | Native AR | Wave staging AR | AR change |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for point, orders in zip(result['points'], result['context_orders']):
        ab, ba = orders['PP_orders_delta_percent']
        lines.append(f"| {point['context']} | {point['control']['PP']:.6f} | {point['candidate']['PP']:.6f} | {point['PP_delta_percent']:+.6f}% | {ab:+.6f}% | {ba:+.6f}% | {point['control']['AR']:.6f} | {point['candidate']['AR']:.6f} | {point['AR_delta_percent']:+.6f}% |")
    lines += ['', 'Rates are tok/s. Each cell has two measured observations per arm.',
              'Opposing order signs and negative cells are retained; this is not an equivalence test.', '',
              '## Aggregate and complete walks', '',
              '| Scope | Native PP | Wave staging PP | PP change | Native AR | Wave staging AR | AR change |',
              '|---|---:|---:|---:|---:|---:|---:|']
    a = result['aggregate']
    lines.append(f"| All 128 contexts | {a['control']['PP']:.6f} | {a['candidate']['PP']:.6f} | {a['PP_delta_percent']:+.6f}% | {a['control']['AR']:.6f} | {a['candidate']['AR']:.6f} | {a['AR_delta_percent']:+.6f}% |")
    lines += ['', '| Order | PP change | AR guard change |', '|---|---:|---:|']
    lines += [f"| {x['order']} | {x['PP_delta_percent']:+.6f}% | {x['AR_delta_percent']:+.6f}% |"
              for x in result['pairs']]
    lines += ['', '| Complete walk | PP | AR |', '|---|---:|---:|']
    lines += [f"| {name} | {rates['PP']:.6f} | {rates['AR']:.6f} |"
              for name, rates in result['walk_aggregates'].items()]
    lines += ['', f'[All 768 warmup/measured samples]({STEM}-SAMPLES.csv).', '',
              '## Numerical, diagnostic and closure evidence', '',
              'All 770 physical prefixes and 768 complete TG128 streams plus two TG1 outputs pass.',
              'Both profiles verify 1,152 late attention calls; ON uses the private kernel, OFF the native.',
              'All 12 dense and 372 early calls stay native, with required complete loaded images',
              'in BOTH arms, unchanged other prefill geometry and ordinary AR dispatch.',
              'Complete runtime-module inventory and task quality are not claimed.', '',
              f"The traced late-attention family changes {early['target_delta_ns'] / 1e9:+.9f}s",
              f"({early['target_latency_delta_percent']:+.6f}% latency); unchanged other kernels change",
              f"{early['other_kernel_delta_ns'] / 1e9:+.9f}s. The complete signed interval ledger",
              'has zero residual. The saved negative diagnostics remain; profiles are not throughput',
              'measurements and do not establish a thermal, bandwidth or algorithmic cause.', '',
              f"Eight commands/review/driver exit0; {result['artifact_hashes_verified']} artifacts hash-verified,",
              'exact frozen CPU replay and two external retirement scans pass.',
              f"Strong SHA256 `{result['strong_sha256']}`;",
              f"release SHA256 `{result['release_sha256']}` at `{result['released_at']}`.",
              'External scans precede CPU replay; no later scan is claimed.',
              'Leases=[] and ports=[] are owner-waived; no waived operation is claimed.',
              f"Sampled CPU peak {peaks['k10temp/temp1_input'] / 1000:.3f}C; limit100C.",
              'No own GPU job or future grant remains.', '',
              '[Result receipt](../../../../../development/validation/qwen-attention-wave-model256k-r641-2026-10-31.json).',
              '[Full original scope and preserved preparation failures](ATTENTION-WAVE-MODEL256K-R641-PLAN.md).', '']
    report = D / (STEM + '.md')
    samples = D / (STEM + '-SAMPLES.csv')
    report.write_text('\n'.join(lines))
    shutil.copyfile(H / 'samples.csv', samples)
    receipt = dict(result, decision=decision, observed_peaks_mC=peaks,
                   early_profile_inputs_crosschecked_with_final_inventory=True,
                   publication_source_sha256=sha(Path(__file__)),
                   raw_result_sha256=sha(H / 'result.json'),
                   CPU_replay_sha256=sha(H / 'independent-exact-CPU-replay.json'),
                   verification_sha256=sha(H / 'verification.json'),
                   performance_files_sha256={str(f.relative_to(R)): sha(f)
                                             for f in (report, samples)})
    destination = R / 'docs/development/validation/qwen-attention-wave-model256k-r641-2026-10-31.json'
    destination.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(dict(published=True, context_cells=128, retained_samples=768,
                          aggregate=result['aggregate'], normal_default_changed=False)))


if __name__ == '__main__':
    main()
