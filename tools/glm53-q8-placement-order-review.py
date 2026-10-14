#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review retained Q8 placement timings at the same within-round order."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--primary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Refusing to overwrite order review')
    primary = json.loads(args.primary.read_text())
    if primary['raw_log_sha256'] != sha256(args.input) or primary['raw_timing_samples'] != 126:
        raise ValueError('Primary report does not match complete raw log')
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    timings = [row for row in rows if row.get('event') == 'q8_placement_timing']
    if len(timings) != 126:
        raise ValueError('Incomplete raw timing grid')
    result = {}
    for role, summary in primary['summaries'].items():
        group = [row for row in timings if row['role'] == role]
        if len(group) != 18:
            raise ValueError('Incomplete role: ' + role)
        retained = []
        by_round = {}
        for row in group:
            round_ = row['round']
            if round_ < 2:
                if not row['warmup']:
                    raise ValueError('Bad warmup flag')
                continue
            if row['warmup'] or round_ > 8 or row['order'] not in (0, 1):
                raise ValueError('Bad retained timing coordinates')
            if row['arm'] != ('copied' if (round_ + row['order']) & 1 else 'mapped'):
                raise ValueError('Bad arm alternation')
            value = row['elapsed_ms']
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('Invalid timing')
            retained.append(row)
            key = (round_, row['order'])
            if key in by_round:
                raise ValueError('Repeated timing coordinate')
            by_round[key] = row
        if len(retained) != 14 or len(by_round) != 14:
            raise ValueError('Missing retained sample')
        strata = {}
        for order in (0, 1):
            mapped = [row['elapsed_ms'] for row in retained
                      if row['order'] == order and row['arm'] == 'mapped']
            copied = [row['elapsed_ms'] for row in retained
                      if row['order'] == order and row['arm'] == 'copied']
            if sorted((len(mapped), len(copied))) != [3, 4]:
                raise ValueError('Unexpected order imbalance')
            m = statistics.median(mapped)
            c = statistics.median(copied)
            strata[str(order)] = {'mapped_ms': m, 'copied_ms': c,
                                  'copied_over_mapped': c / m,
                                  'mapped_n': len(mapped), 'copied_n': len(copied)}
        first = statistics.median(row['elapsed_ms'] for row in retained if row['order'] == 0)
        second = statistics.median(row['elapsed_ms'] for row in retained if row['order'] == 1)
        arm_medians = {arm: statistics.median(row['elapsed_ms'] for row in retained
                       if row['arm'] == arm) for arm in ('mapped', 'copied')}
        outliers = [dict(round=row['round'], order=row['order'], arm=row['arm'],
                         elapsed_ms=row['elapsed_ms']) for row in retained
                    if row['elapsed_ms'] > 10 * arm_medians[row['arm']]]
        result[role] = {'primary_copied_over_mapped': summary['copied_over_mapped_ratio'],
                        'same_order': strata, 'second_over_first': second / first,
                        'outliers_retained': outliers}
    output = {'schema': 'synapse-lie.glm53-q8-placement-order-review.v1',
              'raw_log_sha256': sha256(args.input),
              'primary_report_sha256': sha256(args.primary),
              'retained_rounds_per_role': 7,
              'roles': result,
              'interpretation': 'Same-order strata have only three or four observations per arm. Retain all outliers and original medians; neither stratum alone proves model-level speedup.'}
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'output': str(args.output), 'roles': len(result),
                      'retained_outliers': sum(len(x['outliers_retained']) for x in result.values())}))


if __name__ == '__main__':
    main()
