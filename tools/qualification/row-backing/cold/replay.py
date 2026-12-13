#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the Q4 cold-inode diagnostic against sealed phase clocks and counts."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cold.tickets import partitions
from demand import replay as demand
from prefill import replay as pp
from prefill.replay import read, require, sha


def check_blocked_times(lines):
    """Direct waits can be added only when their time intervals are disjoint."""
    events = [json.loads(v.split(' ', 1)[1]) for v in lines if v.startswith('G01_COLD ')]
    spans = sorted((row[8], row[7]) for row in events if row[8])
    require(all(end <= start for (_, end), (start, _) in zip(spans, spans[1:])),
            'overlapping waits')


def measure(paths, spec, mode, tokens, expected, plan):
    row = demand.measure(paths, spec, mode, tokens, expected, plan)
    trial = '-new-' in spec['name']
    lines = (paths[0] / (spec['name'] + '.stderr')).read_text().splitlines()
    parts = partitions(lines, trial, row['storage'], row['demand'])
    check_blocked_times(lines)
    for point, detail in zip(row['points'], parts, strict=True):
        require(detail['pp_wait_ns'] <= point['pp_ns'] and
                detail['demand_wait_ns'] <= point['tg_ns'], 'wait exceeds phase clock')
        point['reader'] = detail
    return row


def deltas(runs, frontier, phase):
    """Report the paired wall, explicit ticket wait and remaining time changes."""
    def pair(suffix):
        base, trial = [runs[tag + suffix]['points'][frontier] for tag in ('ref-', 'new-')]
        wait = 'pp_wait_ns' if phase == 'pp' else 'demand_wait_ns'
        elapsed = trial[phase + '_ns'] - base[phase + '_ns']
        blocked = trial['reader'][wait] - base['reader'][wait]
        return dict(elapsed_ns=elapsed, blocked_ns=blocked, remainder_ns=elapsed-blocked)
    return [pair('a'), pair('b')]


def compare(runs, mode):
    case = demand.compare(runs, mode)
    for i, point in enumerate(case['comparisons']):
        for phase in ('pp', 'tg'):
            point[phase]['time_changes'] = deltas(runs, i, phase)
    return case


def check_repeat(first, second):
    """Keep the original nonzero I/O observation separate from its zero-I/O repeat."""
    require(first['read_bytes_delta'] == 36864 and second['read_bytes_delta'] == 0,
            'sample I/O')
    require(first['stable_file_identities'] and second['stable_file_identities'] and
            all(first[k] == second[k] for k in ('plan', 'receipt', 'pages')),
            'sample identity')
    a, b = first['samples'], second['samples']
    require(len(a) == len(b) == 4 and
            max(s['wall_start_ns'] + s['elapsed_ns'] for s in a)
            < min(s['wall_start_ns'] for s in b), 'sample order')
    require(all((x['which'], x['bits']) == (y['which'], y['bits'])
                for x, y in zip(a, b, strict=True)), 'sample masks')


def replay(run, build, reference):
    require(sha(run / 'plan.json') ==
            '9f48abc698d43e0e6adf7869200593768c14b385c637791d4ce349248e125ed1',
            'unrecognized cold diagnostic')
    first, repeat = run / 'poststage.json', run / 'poststage-recheck.json'
    check_repeat(read(first), read(repeat))
    require(sha(first) == 'ae8daaa636d670349ced690eb555ba103daaba9e292e938a71dabf90081d8714'
            and sha(repeat) == 'acdf050c921c801aa7c4d714c1086057ae5f35d5912e2303c2e21f0c913e7aa9',
            'parent sample digest')
    data = pp.replay(run, build, reference, source=HERE, poststage=repeat.name,
                     measure_run=measure, compare_runs=compare)
    data['parent_samples'] = {p.name: dict(sha256=sha(p), read_bytes_delta=read(p)['read_bytes_delta'])
                              for p in (first, repeat)}
    report = read(run / 'remote/matched-comparison.json')
    for mode, case in data['cases'].items():
        reviewed = {r['name']: r for r in report['cases']['q4-' + mode]['runs']}
        for row in case['runs']:
            prior = reviewed[row['name']]
            require(row['demand'] == prior['demand'] and [row['storage']] == prior['storage']
                    and [p['reader'] for p in row['points']] == prior['parts'],
                    'review mismatch')
    return data


def ar_budget(point):
    """Accounting against the owner's Q4 reference, without predicting a rate."""
    wall = point['pp_ns'] / 1e6
    wait = point['reader']['pp_wait_ns'] / 1e6
    rest = wall - wait
    return wall, wait, rest, rest - 2048 * 1000 / 1800


def table(data):
    for line in pp.table(data):
        yield '| Cold ' + line[2:]
    for mode, case in data['cases'].items():
        for point in case['comparisons']:
            changes = [f"Wait {mode.upper()}", str(point['frontier'])]
            for phase in ('pp', 'tg'):
                for pair in point[phase]['time_changes']:
                    changes.append(' / '.join(f"{pair[key+'_ns']/1e6:+.2f}"
                                              for key in ('elapsed','blocked','remainder')))
            yield '| ' + ' | '.join(changes) + ' |'
    for run in data['cases']['ar']['runs']:
        times = ar_budget(run['points'][0])
        yield '| ' + run['name'] + ' | ' + ' | '.join(f'{v:.2f}' for v in times) + ' |'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'build', 'reference'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--check-table', type=Path)
    parser.add_argument('--table', action='store_true')
    args = parser.parse_args()
    result = replay(args.run, args.build, args.reference)
    lines = list(table(result))
    if args.check_table:
        doc = args.check_table.read_text().splitlines()
        for row in lines:
            require(doc.count(row) == 1, 'stale or duplicate row ' + row)
    print('\n'.join(lines) if args.table else json.dumps(result, sort_keys=True, indent=2))
