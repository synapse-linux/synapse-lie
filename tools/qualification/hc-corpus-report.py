# SPDX-License-Identifier: MIT
"""Render all cells of a closed HC corpus comparison; never run inference.

Input must already have passed its frozen raw-record/module/numerical reader.
This adds independent rate/divisor/sample-retention and interval-closure gates.
"""
import csv
import hashlib
import math
from pathlib import Path


def positive_int(value):
    assert type(value) is int and value > 0
    return value


def statistics(review, plan):
    assert review['passed'] is True and review['excluded_samples'] == 0
    assert review['ABBA'] is True and review['MTP_optimization_paused'] is True
    assert review['normal_default_changed'] is False and review['quality_assessed'] is False
    assert review['all_physical_prefixes_and_full_native_outputs_checked'] is True
    depths = plan['depths']
    assert depths == list(range(2048, depths[-1] + 1, 2048))
    assert plan['chunk'] == 2048 and plan['tg'] == 128
    assert plan['expected_identity']['mode'] == 'ar'
    assert plan['expected_identity']['mtp_draft_tokens_requested'] == 0
    runs = review['runs']
    names = ['control-warmup', 'candidate-warmup', 'control-a', 'candidate-a', 'candidate-b', 'control-b']
    assert [x['case'] for x in runs] == names
    baseline = runs[0]['points']
    for run in runs:
        assert type(run['candidate']) is bool
        assert run['candidate'] == run['case'].startswith('candidate')
        assert run['predeclared_process_warmup'] == run['case'].endswith('warmup')
        assert run['performance_assessed'] == (not run['predeclared_process_warmup'])
        assert [x['context'] for x in run['points']] == depths
        for i, point in enumerate(run['points']):
            positive_int(point['prefill_ns']); positive_int(point['decode_ns'])
            assert len(point['native_output_ids']) == 128
            assert all(type(n) is int and 0 <= n < 248320 for n in point['native_output_ids'])
            assert point['native_output_ids'] == baseline[i]['native_output_ids']
            assert point['physical_input_sha256'] == baseline[i]['physical_input_sha256']
    measured = [x for x in runs if x['performance_assessed']]
    assert [x['case'] for x in measured] == names[2:]
    n = len(depths)
    assert review['measured_frontiers'] == 4 * n
    assert review['predeclared_warmup_frontiers'] == 2 * n
    profiles = review['profiles']
    diagnostic = sum(len(x['points']) if 'points' in x else 1 for x in profiles)
    assert review['diagnostic_frontiers'] == diagnostic
    assert review['actual_original_model_frontiers'] == 6 * n + diagnostic
    by_name = {x['case']: x for x in measured}
    points = []
    for i, depth in enumerate(depths):
        arms = {v: [x['points'][i] for x in measured if x['candidate'] is v] for v in [False, True]}
        row = dict(context=depth, control={}, candidate={})
        for v in [False, True]:
            for label, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
                row['candidate' if v else 'control'][label] = 2 * tokens * 1e9 / sum(x[key] for x in arms[v])
        for label, key in [('PP', 'prefill_ns'), ('AR', 'decode_ns')]:
            row[label + '_delta_percent'] = (row['candidate'][label] / row['control'][label] - 1) * 100
            row[label + '_positive_pairs'] = sum(
                by_name['candidate-' + suffix]['points'][i][key] < by_name['control-' + suffix]['points'][i][key]
                for suffix in ['a', 'b'])
        points.append(row)
    assert len(points) == len(review['points'])
    for computed, saved in zip(points, review['points'], strict=True):
        assert computed.keys() == saved.keys()
        for key, value in computed.items():
            if type(value) is dict:
                assert value.keys() == saved[key].keys()
                for k, v in value.items():
                    assert math.isfinite(saved[key][k]) and math.isclose(v, saved[key][k], rel_tol=1e-13, abs_tol=1e-12)
            elif type(value) is float:
                assert math.isfinite(saved[key]) and math.isclose(value, saved[key], rel_tol=1e-13, abs_tol=1e-12)
            else:
                assert value == saved[key]
    aggregate = {}
    for label, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
        totals = {v: sum(point[key] for run in measured if run['candidate'] is v for point in run['points'])
                  for v in [False, True]}
        values = {v: 2 * n * tokens * 1e9 / totals[v] for v in [False, True]}
        pairs = []
        for suffix in ['a', 'b']:
            control = sum(x[key] for x in by_name['control-' + suffix]['points'])
            candidate = sum(x[key] for x in by_name['candidate-' + suffix]['points'])
            pairs.append((control / candidate - 1) * 100)
        aggregate[label] = dict(control_tps=values[False], candidate_tps=values[True],
            delta_percent=(values[True] / values[False] - 1) * 100, paired_delta_percent=pairs,
            equal_token_observations=2 * n, tokens_per_observation=tokens)
    for ledger in review['profile_ledgers']:
        d = ledger['interval_deltas_ns']
        assert ledger['performance_assessed'] is False and ledger['complete_operator'] is True
        assert sum(ledger['kernel_delta_ns'].values()) == d['kernel_ns']
        assert d['kernel_ns'] - d['overlap_ns'] + d['gap_ns'] - d['span_ns'] == ledger['closure_residual_ns'] == 0
    assert review['profile_ledgers']
    return dict(points=points, summary=dict(cells=n, full_curve_equal_token=aggregate,
        PP_positive_cells=sum(x['PP_delta_percent'] > 0 for x in points),
        PP_negative_cells=sum(x['PP_delta_percent'] < 0 for x in points),
        PP_positive_cell_pairs=sum(x['PP_positive_pairs'] for x in points),
        PP_both_pairs_positive=sum(x['PP_positive_pairs'] == 2 for x in points)),
        samples_retained=6*n, measured_samples=4*n, warmup_samples=2*n,
        causal_AR_optimization=False, task_quality_assessed=False)


def comparison_description(plan, variant, normal_delivery):
    assert type(normal_delivery) is bool
    if not normal_delivery:
        assert plan['same_binary'] is True and plan['same_executable_path'] is True
        return 'Same executable/path/module, private process-static ' + variant + ' OFF/ON.\n'
    assert plan['same_binary'] is False and plan['same_executable_path'] is False
    assert plan['normal_candidate_automatic'] is True
    assert plan['normal_selected_runtime_unchanged'] is True
    assert plan['selected_normal_build_unchanged'] is True
    assert plan['candidate_is_normal_default'] is False
    digests = [plan[k + '_binary_sha256'] for k in ['control', 'candidate']]
    assert all(type(d) is str and len(d) == 64 and
               all(c in '0123456789abcdef' for c in d) for d in digests)
    assert digests[0] != digests[1]
    paths = [plan['local_inputs']['qwen-' + role] for role in ['control', 'candidate']]
    assert all(type(p) is str and p and '\n' not in p and '\r' not in p for p in paths)
    assert paths[0] != paths[1]
    return 'Distinct normal control/candidate executables, automatic ' + variant + ' selection.\n'


def render(review, plan, directory, prefix, *, title='Matched HC corpus-walk results',
           variant='HC', normal_delivery=False):
    assert plan['normal_default_changed'] is False
    assert all(type(value) is str and value and '\n' not in value and '\r' not in value
               for value in (title, variant))
    comparison = comparison_description(plan, variant, normal_delivery)
    result = statistics(review, plan)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for point in result['points']:
        rows.append(dict(context=point['context'], control_PP=point['control']['PP'],
            candidate_PP=point['candidate']['PP'], PP_delta_percent=point['PP_delta_percent'],
            PP_positive_pairs=point['PP_positive_pairs'], control_AR=point['control']['AR'],
            candidate_AR=point['candidate']['AR'], AR_delta_percent=point['AR_delta_percent']))
    with (directory / (prefix + '.csv')).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    samples = []
    for run in review['runs']:
        for point in run['points']:
            row = dict(case=run['case'], candidate=run['candidate'],
                measured=run['performance_assessed'], context=point['context'])
            for key in ['prefill_ns', 'decode_ns', 'total_ns', 'checkpoint_capture_ns',
                        'checkpoint_restore_ns', 'snapshot_payload_bytes', 'physical_input_sha256']:
                row[key] = point[key]
            samples.append(row)
    with (directory / (prefix + '-SAMPLES.csv')).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(samples)
    text = '<!-- SPDX-License-Identifier: MIT -->\n# ' + title + '\n\n'
    text += 'C1 AR/noMTP, PP2048/chunk2048/TG128. All warm and measured cells retained.\n'
    text += comparison
    text += 'Temporary snapshot transfer is outside suffix PP/TG and inside totals.\n\n'
    text += ('| Context | Control PP | Candidate PP | PP delta | Control AR | Candidate AR | PP positive pairs |\n'
             if normal_delivery else
             '| Context | OFF PP | ON PP | PP delta | OFF AR | ON AR | PP positive pairs |\n')
    text += '|---:|---:|---:|---:|---:|---:|---:|\n'
    for x in rows:
        text += f"| {x['context']} | {x['control_PP']:.3f} | {x['candidate_PP']:.3f} | {x['PP_delta_percent']:+.6f}% | {x['control_AR']:.3f} | {x['candidate_AR']:.3f} | {x['PP_positive_pairs']}/2 |\n"
    for label in ['PP', 'AR']:
        x = result['summary']['full_curve_equal_token'][label]
        text += f"\nEqual-token {label}: {x['control_tps']:.6f} to {x['candidate_tps']:.6f} tok/s ({x['delta_percent']:+.6f}%).\n"
        text += 'Pair changes: ' + ' / '.join(f'{v:+.6f}%' for v in x['paired_delta_percent']) + '.\n'
    text += '\nSeparate profiles are diagnostic and their times are never subtracted from measured throughput.\n'
    text += 'An unchanged decode path makes AR an end-to-end guard, not a causal decode-kernel speedup.\n'
    text += 'Numerical retained-route parity is not task quality or original-F32 fidelity.\n'
    text += 'This renderer does not promote a normal default or establish all-cell noninferiority.\n'
    (directory / (prefix + '.md')).write_text(text)
    result['published_sha256'] = {}
    for suffix in ['.csv', '-SAMPLES.csv', '.md']:
        path = directory / (prefix + suffix)
        result['published_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result
