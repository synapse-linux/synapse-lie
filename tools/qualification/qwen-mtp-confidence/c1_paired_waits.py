#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Disjoint host waits within three original-file Q4 AR and Q2 MTP diagnostics."""
import argparse
import json
from pathlib import Path

import c1_reverse as reverse
import c1_row_clock as clock
from report import check, read


def history(evidence):
    def folder(suffix):
        return evidence / ('g01-unified-' + suffix + '-20261213-r1')

    earlier = folder('long-quad-reverse')
    tickets = folder('row-clock')
    pages = folder('pages')
    first = reverse.report(earlier, folder('long-quad-owner-build'), folder('long-quad-first2k'),
                           folder('long-quad-build'), folder('ar-tail-first2k'),
                           evidence/'g01-unified-halo-walk256k-20261212-r1')
    yield 'host', earlier, first['window'], 2
    for name, run, build, parent in [('tickets', tickets, 'row-clock-build', None),
                                     ('pages', pages, 'pages-build', tickets)]:
        result = clock.report(run, folder(build), earlier, parent)
        yield name, run, result['window'], 3


def partition(job, stage, calls):
    pp, tg = [job['checkpoint_'+phase+'_ns'] for phase in ('prefill', 'decode')]
    executor = sum(r['service_ns'] for r in calls)
    check(0 <= stage['wait_ns'] <= stage['service_ns'] <= pp, 'prefill clock')
    check(0 < executor == job['decode_ns'] <= tg, 'executor clock')
    check(all(0 <= r['reader_ns'] <= r['service_ns']-r['stream_ns'] and
              r['stream_ns'] >= 0 for r in calls), 'nested interval')
    wait = sum(r['reader_ns'] for r in calls)
    stream = sum(r['stream_ns'] for r in calls)
    return dict(pp=pp, pp_wait=stage['wait_ns'], pp_remaining=pp-stage['wait_ns'],
                tg=tg, tg_wait=wait, tg_remaining=tg-wait, stream=stream,
                other_executor=executor-wait-stream, outside_executor=tg-executor)


def compare(control, quad):
    (a, c), (b, d) = control, quad
    differing_credits = []
    for x, y in zip(c, d, strict=True):
        check((x['position'], x['emitted']) == (y['position'], y['emitted']), 'token transition')
        if x['reserved'] != y['reserved']:
            differing_credits.append([x['position'], x['reserved'], y['reserved']])
    changes = {k: b[k] - a[k] for k in a}
    check(changes['tg_remaining'] == sum(changes[k] for k in
          ('stream', 'other_executor', 'outside_executor')), 'double counting')
    return dict(control_ns=a, quad_ns=b, change_ns=changes,
                different_reservations=differing_credits, calls=len(c))


def audit(evidence):
    result = {}
    for kind, root, receipt, size in history(evidence):
        remote = root/'remote'
        plan = read(remote/'plan.json')
        tokens = read(remote/'tokens.json')
        check(receipt['plan_sha256'] == {'host': reverse.PLAN, 'tickets': clock.PLAN,
                                        'pages': clock.PAGE_PLAN}[kind], 'probe plan')
        pairs = {}
        for label in clock.ORDERS:
            model, mode = label.split('-')
            pairs[label] = {}
            for tag in 'abc'[:size]:
                inputs = []
                for arm in ('control', 'quad'):
                    name = f'observe-{label}-{arm}-{tag}'
                    lines = (remote/(name+'.stderr')).read_text().splitlines()
                    job, _ = reverse.one_job(remote, name, tokens, mode,
                                             plan['archived_outputs'][model],
                                             plan['expected_counts'][label])
                    calls = reverse.owner(lines, job)
                    inputs.append((partition(job, reverse.prefill(lines), calls), calls))
                pairs[label][tag] = compare(*inputs)
        result[kind] = dict(window=receipt, pairs=pairs)
    return result


def table(data):
    for kind in ('host', 'tickets', 'pages'):
        for label in clock.ORDERS:
            for tag, sample in data[kind]['pairs'][label].items():
                row = [f'Clocks {kind}', label.upper(), tag, str(len(sample['different_reservations']))]
                row.extend(f"{sample['change_ns'][field]/1e6:+.2f}" for field in
                           ('pp', 'pp_wait', 'pp_remaining', 'tg', 'tg_wait', 'tg_remaining', 'stream'))
                yield '| ' + ' | '.join(row) + ' |'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    parser.add_argument('--table', action='store_true')
    args = parser.parse_args()
    report = audit(args.evidence)
    rows = list(table(report))
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in rows:
            check(lines.count(row) == 1, 'stale or duplicate row ' + row)
    print('\n'.join(rows) if args.table else json.dumps(report, sort_keys=True, indent=2))
