# SPDX-License-Identifier: MIT
"""Independent integer-duration check of every CSV sample and report cell."""
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(Path(p).read_bytes())
METRICS = [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]


def sha(p):
    with Path(p).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_rows(review, result, rows, text):
    assert len(rows) == 768 and len(review['runs']) == 6
    actual = {(x['case'], int(x['context'])): x for x in rows}
    assert len(actual) == 768
    expected = {}
    for run in review['runs']:
        assert [x['context'] for x in run['points']] == list(range(2048, 262145, 2048))
        for point in run['points']:
            key = run['case'], point['context']
            expected[key] = run, point
            row = actual[key]
            assert row['arm'] == ('candidate' if run['candidate'] else 'control')
            assert row['warmup'] == str(run['predeclared_process_warmup'])
            assert row['measured'] == str(run['performance_assessed'])
            for metric, ns, tokens in METRICS:
                assert type(point[ns]) is int and point[ns] > 0
                assert row[ns] == str(point[ns])
                assert float(row[metric]) == float(Fraction(tokens * 10**9, point[ns]))
    assert set(expected) == set(actual)
    measured = [(run, point) for run, point in expected.values() if run['performance_assessed']]
    assert len(measured) == 512
    for candidate, arm in [(False, 'control'), (True, 'candidate')]:
        points = [point for run, point in measured if run['candidate'] is candidate]
        assert len(points) == 256
        for metric, ns, tokens in METRICS:
            value = float(Fraction(len(points) * tokens * 10**9, sum(x[ns] for x in points)))
            assert result['aggregate'][arm][metric] == value
    table = []
    for line in text.splitlines():
        if not line.startswith('| '): continue
        fields = [x.strip() for x in line.split('|')[1:-1]]
        if fields and fields[0].isascii() and fields[0].isdecimal(): table.append(fields)
    assert len(table) == 128
    for i, (published, point) in enumerate(zip(table, result['points'], strict=True)):
        depth = (i + 1) * 2048
        assert point['context'] == depth and published[0] == str(depth) and len(published) == 11
        values = {}
        order = result['context_orders'][i]
        assert order['context'] == depth
        for metric, ns, tokens in METRICS:
            for candidate, arm in [(False, 'control'), (True, 'candidate')]:
                points = [p for run, p in measured if run['candidate'] is candidate and p['context'] == depth]
                value = float(Fraction(2 * tokens * 10**9, sum(x[ns] for x in points)))
                assert value == point[arm][metric]
                values[arm + metric] = value
            change = (values['candidate' + metric] / values['control' + metric] - 1) * 100
            assert change == point[metric + '_delta_percent']
            values[metric] = change
            for suffix, label in [('a', 'AB'), ('b', 'BA')]:
                old = expected[('control-' + suffix, depth)][1][ns]
                new = expected[('candidate-' + suffix, depth)][1][ns]
                change = (old / new - 1) * 100
                assert order[label][metric + '_delta_percent'] == change
                values[label + metric] = change
        wanted = [str(depth), f"{values['controlPP']:.6f}", f"{values['candidatePP']:.6f}",
            f"{values['PP']:+.6f}%", f"{values['ABPP']:+.6f}%", f"{values['BAPP']:+.6f}%",
            f"{values['controlAR']:.6f}", f"{values['candidateAR']:.6f}", f"{values['AR']:+.6f}%",
            f"{values['ABAR']:+.6f}%", f"{values['BAAR']:+.6f}%"]
        assert published == wanted, ('Wrong serialized context row', depth)


def main():
    p = read(H / 'window-plan.json')
    r = H / p['label']
    review = read(r / 'independent-review.json')
    x = read(H / 'result.json')
    f = R / 'docs/development/validation/qwen-hc-up-panel-model256k-r647-2026-10-31.json'
    receipt = read(f)
    d = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    report = d / 'HC-UP-PANEL-MODEL256K-R647.md'
    sample = d / 'HC-UP-PANEL-MODEL256K-R647-SAMPLES.csv'
    assert receipt['report_sha256'] == sha(report) and receipt['sample_csv_sha256'] == sha(sample)
    assert receipt['results'] == x
    for key in ['source_sha256', 'evidence_sha256', 'postprocessors_sha256']:
        for path, digest in receipt[key].items(): assert sha(R / path) == digest, path
    parent = read(H.parent / 'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
    for pin in [*parent['archives'].values(), *parent['binaries'].values()]: assert sha(R / pin['path']) == pin['sha256']
    strong = read(r / 'strong-closure.json')
    assert len(strong['artifact_hashes']) == x['artifact_hashes_verified']
    for name, digest in strong['artifact_hashes'].items():
        file = R / p['local_inputs'][name] if name == 'qwen-bench' else r / name
        assert sha(file) == digest, name
    with sample.open() as stream: rows = list(csv.DictReader(stream))
    verify_rows(review, x, rows, report.read_text())
    for profile in review['profiles']:
        assert profile['target_calls'] == 12032 and profile['preparation_calls'] == 96
        assert profile['policy']['actual_image_roles'] == ['parent', 'candidate', 'carry']
        assert profile['policy']['hc_preparation']['actual_source_inventory'] == p['expected_hc_inventory']
    ledger = review['profile_ledgers'][0]
    assert sum(ledger['kernel_delta_ns'].values()) == ledger['interval_deltas_ns']['kernel_ns']
    assert ledger['closure_residual_ns'] == 0
    assert read(H / 'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
    assert x['actual_case_exits'] == [0] * 8 and x['actual_independent_review_exit'] == 0
    assert receipt['normal_default_changed'] is False and receipt['full256K_model_qualification_complete']
    assert receipt['goal_complete'] is False
    out = dict(passed=True, CPU_only=True, new_GPU_work=False,
        all768samples_exact=True, all128serialized_context_rows_and_orders_exact=True,
        no_context_or_sign_removed=True, warmups_excluded=True,
        all_artifact_hashes_and_exact_replay=True, model_launch_preparation_and_inventory_verified=True,
        profile_timing_closure_ns=0, report_and_receipt_bindings_exact=True,
        normal_default_changed=False, goal_complete=False)
    (H / 'publication-verification.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
