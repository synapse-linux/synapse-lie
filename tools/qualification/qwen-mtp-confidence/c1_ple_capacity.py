#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare original Q4 session allocation at constant YaRN2 and PP2048."""
from argparse import ArgumentParser
import json
from pathlib import Path

import c1_ple_startup as startup
from c1_reverse import aligned, owner
from primary_hint.service import records
from report import check, read

PLAN = 'fc911fa895adf56d57f37305fecd49f997cb71b6af9eccb7b9cf8e7f72ed376b'
RUN = 'g01-ple-capacity-20261216-r1'
CAPACITY = (262273, 4096, 4096, 262273)


def summarize(samples):
    start, end, issue = samples[-3:]
    check([s[1] for s in (start, end, issue)] == ['sequence_begin', 'sequence_end', 'issue']
          and sum(s[1] == 'sequence_begin' for s in samples) == 1, 'ambiguous session')
    return dict(missing_before=start[4], missing_after=end[4], missing_issue=issue[4],
                allocation_bytes=end[17]-start[17], available_drop_kib=start[10]-end[10],
                scans=end[11]-start[11], direct=end[12]-start[12],
                earlier_missing=any(s[4] for s in samples[:-2]),
                advice=bool(issue[14] or issue[16]))


def compare(long, short, limit):
    allocated = long['allocation_bytes']-short['allocation_bytes']
    scanned = long['scans']-short['scans']
    missing = long['missing_issue']-short['missing_issue']
    eligible = (allocated >= limit and
                not any(s['earlier_missing'] or s['advice'] for s in (long, short)))
    return dict(delta_bytes=allocated, delta_scans=scanned, delta_missing=missing,
                eligible=eligible, supports=eligible and scanned > 0 and missing > 0)


def audit(evidence):
    result = startup.audit(evidence, run=RUN, digest=PLAN, previous=startup.PLAN,
                           prior_run=startup.RUN, capacities=CAPACITY)
    rules = result['rules']
    plan = read(evidence/RUN/'plan.json')
    check(plan['orders'] == {'q4-ar': 'ABBA'} and tuple(rules['capacities']) == CAPACITY
          and rules['minimum_allocation_gap_bytes'] == 8*2**30, 'different contrast')
    by_arm, calls, identities, dispatches = {}, {}, [], []
    for (key, case), capacity in zip(result['cases'].items(), CAPACITY, strict=True):
        name = 'observe-q4-ar-ordinary-'+key
        remote = evidence/RUN/'remote'
        events = [json.loads(line) for line in (remote/(name+'.jsonl')).read_text().splitlines()]
        identity, = (r for r in events if r['event'] == 'identity')
        check(identity.pop('context_capacity') == capacity, 'capacity mismatch')
        identities.append(identity)
        dispatch, = (r for r in events if r['event'] == 'kernel_dispatch')
        dispatches.append(dispatch)
        job, = (r for r in events if r['event'] == 'job')
        lines = (remote/(name+'.stderr')).read_text().splitlines()
        calls[key] = owner(lines, job)
        blocks = sum(v[6] for v in records(lines, 'G01_READ_SERVICE') if v[0] > 1)
        by_arm[key] = dict(capacity=capacity, tg_blocks=blocks, **summarize(case['stage_samples']))
    check(all(i == identities[0] for i in identities), 'additional identity difference')
    check(all(d == dispatches[0] for d in dispatches), 'different dispatch summary')
    pairs = [dict(long=x, short=y, **compare(by_arm[x], by_arm[y], rules['minimum_allocation_gap_bytes']))
             for x, y in ('ab', 'dc')]
    result.update(sessions=by_arm, contrasts=pairs, decode=aligned(calls),
                  supports_both=all(pair['supports'] for pair in pairs))
    return result


def table(data):
    for key, s in data['sessions'].items():
        case = data['cases'][key]
        yield (f"| capacity {key} | {s['capacity']} | {s['allocation_bytes']/2**30:.3f} | "
               f"{s['available_drop_kib']/2**20:.3f} | {s['scans']} | {s['missing_before']} | "
               f"{s['missing_after']} | {s['missing_issue']} | {case['worker_blocks']/2048:.2f} | "
               f"{case['wait_ns']/1e6:.2f} | {2048e9/case['pp_ns']:.2f} |")
    for key, stats in data['decode'].items():
        case = data['cases'][key]
        t = stats['totals_ns']
        yield (f"| interval {key} | {case['stage_less_wait_ns']/1e6:.2f} | "
               f"{data['sessions'][key]['tg_blocks']/2048:.2f} | "
               f"{t['reader']/1e6:.2f} | {t['stream']/1e6:.2f} | "
               f"{t['service']/1e6:.2f} | {128e9/case['tg_ns']:.2f} |")


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    args = parser.parse_args()
    data = audit(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, 'stale or duplicate row '+row)
    print(json.dumps(data, indent=2))
