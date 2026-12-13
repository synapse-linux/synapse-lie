#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q4 demand-only change with identical split prefill in both arms."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prefill import replay as pp
from prefill.replay import read, require, sha


def read_counts(lines, storage, trial):
    counts = [json.loads(v.removeprefix('G01_DEMAND '))
              for v in lines if v.startswith('G01_DEMAND ')]
    require(len(counts) == 1 and isinstance(counts[0], list) and len(counts[0]) == 2,
            'demand counters')
    demand = counts[0]
    require(len(storage) == 3 and all(type(v) is int and v >= 0 for v in storage + demand),
            'counter domain')
    require(32768 <= sum(storage[:2]) <= 131072 and storage[2] > 0, 'prefill selection')
    # Logical reads can require several pread calls. Bypass counts calls
    # outside the prefill selector, including retries and other ticket sizes.
    require(sum(demand) <= storage[2], 'demand exceeds calls')
    require(trial or demand == [0, 0], 'unexpected demand selection in control')
    return demand


def measure(paths, spec, mode, tokens, expected, plan):
    trial = '-new-' in spec['name']
    row = pp.measure(paths, spec, mode, tokens, expected, plan,
                     reader='demand' if trial else 'trial')
    lines = (paths[0] / (spec['name'] + '.stderr')).read_text().splitlines()
    row['demand'] = read_counts(lines, row['storage'], trial)
    return row


def compare(runs, mode):
    case = pp.compare(runs, mode)
    case['reached'] = all(runs['new-' + suffix]['demand'][1] > 0 for suffix in 'ab')
    case['median_tg_change_pct'] = median(p['tg']['change'] for p in case['comparisons'])
    case['trial_passed'] = (case['timing_screen'] and case['reached']
                            and case['median_tg_change_pct'] > 0
                            and case['changed_ids'] == 0
                            and all(p['same_drafts'] for p in case['comparisons']))
    return case


def replay(run, build, reference):
    require(sha(run / 'plan.json') ==
            '54d4dbba2f3231a654efaae20329a0305487bdb9303ef95be24144ddc6c802c0',
            'unrecognized demand window')
    data = pp.replay(run, build, reference, source=HERE,
                     measure_run=measure, compare_runs=compare)
    report = read(run / 'remote/matched-comparison.json')
    for mode, case in data['cases'].items():
        reviewed = {r['name']: r for r in report['cases']['q4-' + mode]['runs']}
        for row in case['runs']:
            prior = reviewed[row['name']]
            require(row['demand'] == prior['demand'] and [row['storage']] == prior['storage'],
                    'review counters')
    return data


def table(data):
    for line in pp.table(data):
        yield '| Demand ' + line[2:]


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
