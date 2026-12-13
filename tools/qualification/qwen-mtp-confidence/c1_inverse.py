#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce the two unprofiled model groups with complementary launch ranks."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_grouped as grouped
from c1_model_order import INVERSE, ORDERS
from c1_pair_masks import classify, encode
from report import check, read, sha

PLAN = 'dfaeed74a6cc747c58bd4f402dfadc27231b30c8ccfe55787e7d0a20b094c322'


def summarize(rows):
    if not rows:
        return {'pairs': 0}
    out = {'pairs': len(rows)}
    for phase in ('pp', 'tg'):
        key = phase + '_pct'
        values = [r[key] for r in rows]
        out[key] = dict(min=min(values), median=median(values), max=max(values),
                        wins=sum(v > 0 for v in values))
    return out


def strata(rows):
    return {match: summarize([r for r in rows.values() if r['match'][match]])
            for match in ('model_equal', 'both_equal')} | {'all': summarize(list(rows.values()))}


def contrasts(label, first, second, masks):
    """Report within-panel and equal-rank contrasts separately. They reuse observations."""
    panels = {'original': first, 'inverse': second}
    check(first['order'] == ORDERS[label] and second['order'] == INVERSE[label], 'order')
    same_rank = {}
    within = {}
    for i, tag in enumerate('abcd'):
        for index, panel in panels.items():
            within[index+'-'+tag] = dict(match=masks[tag][index],
                                         pp_pct=panel['pp']['paired_pct'][i],
                                         tg_pct=panel['tg']['paired_pct'][i])
        for pos in (2*i, 2*i+1):
            key = 'rank'+str(pos+1)
            a, b = (first, second) if first['order'][pos] == 'A' else (second, first)
            same_rank[key] = dict(match=masks[tag][key],
                                  control_in='original' if a is first else 'inverse')
            for phase in ('pp', 'tg'):
                x, y = a[phase]['control'][i], b[phase]['candidate'][i]
                same_rank[key][phase+'_pct'] = 100*(y/x-1)
    return dict(within=within, same_rank=same_rank,
                within_summary=strata(within), same_rank_summary=strata(same_rank))


def report(root):
    first = root/'g01-unified-quad-clock-20261213-r1'
    second = root/'g01-unified-quad-inverse-20261213-r1'
    plan = read(second/'plan.json')
    check(sha(second/'plan.json') == PLAN and
          plan['match_sha256'] == sha(Path(__file__).with_name('c1_pair_masks.py')), 'matcher')
    match = classify(first/'remote', second/'remote')
    check(encode(match) == (second/'pre-timing-masks.json').read_text(), 'mask classification')
    baseline = grouped.report(root)
    inverse = grouped.report(root, run='quad-inverse', parent_run='quad-clock',
                             digest=PLAN, orders=INVERSE)
    for k in ('binary', 'build', 'tokens', 'trace_plan'):
        check(baseline[k] == inverse[k], 'complement changed '+k)
    analysis = {}
    for label in ORDERS:
        a, b = [v['cases'][label] for v in (baseline, inverse)]
        check(a['counts'] == b['counts'], 'speculation changed')
        analysis[label] = contrasts(label, a, b, match[label])
        analysis[label]['original_pass'] = a['passed']
    return dict(inverse=inverse, original_window=baseline['window'], analysis=analysis)


def table(data):
    yield from grouped.table(data['inverse'], pair_title='Inverse', summary_title='Inverted')
    for label in ORDERS:
        stats = data['analysis'][label]
        for heading, key in [('Within', 'within_summary'), ('Rank', 'same_rank_summary')]:
            for group in ('all', 'model_equal', 'both_equal'):
                summary = stats[key][group]
                cells = [heading+' '+label.upper(), group.replace('_',' '), str(summary['pairs'])]
                for phase in ('pp_pct', 'tg_pct'):
                    if summary['pairs']:
                        v = summary[phase]
                        cells.append(f"{v['median']:+.3f}% [{v['min']:+.3f}, {v['max']:+.3f}]")
                    else:
                        cells.append('—')
                yield '| ' + ' | '.join(cells) + ' |'


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('evidence', type=Path)
    arg.add_argument('--check-table', type=Path)
    arg.add_argument('--table', action='store_true')
    args = arg.parse_args()
    data = report(args.evidence)
    lines = list(table(data))
    if args.check_table:
        doc = args.check_table.read_text().splitlines()
        for row in lines:
            check(doc.count(row) == 1, 'stale or duplicate row '+row)
    print('\n'.join(lines) if args.table else json.dumps(data, sort_keys=True, indent=2))
