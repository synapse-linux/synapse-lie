#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Relate PLE consumer waits to storage observations and isolate fixture costs."""
import argparse
from itertools import pairwise
import json
from pathlib import Path

from c1_attention import closed_inventory, release
from c1_ple_hint import PLAN as ADVICE
from c1_ple_paced import PLAN as PACED
from primary_hint.review_view import review
from primary_hint.service import records
from primary_hint.timeline import PART
from report import check, read, sha
from row_clock.spans import clocks, union

HERE = Path(__file__).resolve().parent
VIEW = '1f6996ff30c4f3ea0d8326a4c6967de96215b2971a45ec635801fb0598c04c74'
CONTROLS = {
    'hint': (ADVICE, 'eff927946cbae327a0dbc552573b0128fd5e73d6e6d82deaf0352d01a3dfa727'),
    'paced': (PACED, 'ce14fffc98dab03e97db755903822f75f7e1e1aef608c3a2ac604bc2b774724b'),
}


def inside(samples, left, right):
    """Only whole samples inside the owner's wait. Give an outer bound too."""
    check(0 < left < right and all(0 < s['start_ns'] <= s['end_ns'] for s in samples)
          and all(a['end_ns'] <= b['start_ns'] for a, b in pairwise(samples)), 'sample clock')
    previous = [s for s in samples if s['end_ns'] <= left]
    inner = [s for s in samples if left <= s['start_ns'] and s['end_ns'] <= right]
    after = [s for s in samples if right <= s['start_ns']]
    check(previous and len(inner) >= 2 and after, 'insufficient device samples')
    block = [s['block'][PART] for s in [previous[-1], *inner, after[0]]]
    check(all(type(s['inflight']) is int and s['inflight'] >= 0 for s in block),
          'invalid outstanding count')
    fields = ('write_ios', 'write_sectors', 'read_ios', 'read_sectors', 'read_ms')
    for key in fields:
        check(all(type(s[key]) is int and s[key] >= 0 for s in block)
              and all(a[key] <= b[key] for a, b in pairwise(block)), 'disk regression '+key)
    process = [s['process']['read_bytes'] for s in inner]
    check(all(type(x) is int and x >= 0 for x in process)
          and all(a <= b for a, b in pairwise(process)), 'process regression')
    deltas = {key: block[-2][key]-block[1][key] for key in fields}
    check(deltas['read_ios'] > 0, 'no bracketed read completions')
    return dict(**deltas, samples=len(inner), peak=max(r['inflight'] for r in block[1:-1]),
                process_bytes=process[-1]-process[0],
                outer_write_sectors=block[-1]['write_sectors']-block[0]['write_sectors'],
                max_sample_ns=max(r['end_ns']-r['start_ns'] for r in inner),
                inner_start_ns=inner[0]['end_ns']-left, inner_end_ns=right-inner[-1]['start_ns'],
                outer_lead_ns=left-previous[-1]['start_ns'], outer_lag_ns=after[0]['end_ns']-right)


def waits(scope, control):
    digest, strong = CONTROLS[control]
    plan, report, receipt = release(scope, digest)
    check(receipt['strong_sha256'] == strong, 'unrecognized sample inventory')
    cases = {}
    remote = scope/'remote'
    for step in plan['work'][1:]:
        key = step['name']
        check(key.startswith('observe-') and key not in cases, 'case name')
        lines = (remote/(key+'.stderr')).read_text().splitlines()
        samples = [json.loads(v) for v in (remote/(key+'.block.jsonl')).read_text().splitlines()]
        stage, = records(lines, 'G01_PLE')
        first, *_ = clocks(lines)
        probe = report['probes'][key]
        check(len(samples) == probe['disk_samples'] and first['calls'] == 32055
              and stage[4:6] == [first['submitted_ns'], first['ready_ns']], 'observation mismatch')
        left, right = stage[8:10]
        check(stage[4] <= left <= stage[5] <= right <= stage[11], 'wait order')
        reads = [(r[12], r[12]+r[11]) for r in records(lines, 'G01_BATCH') if r[0] == 1]
        lower = union((max(a, left), min(b, right)) for a, b in reads if max(a, left) < min(b, right))
        check(0 <= lower <= right-left, 'read union')
        exit_info = read(remote/(key+'-exit.json'))
        before, after = [exit_info['vm_'+k]['counters'] for k in ('before','after')]
        changes = {k: after[k]-before[k] for k in ('pswpout','pgscan_direct','pgscan_kswapd')}
        check(min(changes.values()) >= 0, 'VM counters regressed')
        cases[key] = dict(wait_ns=right-left, longest_union_ns=lower,
                          worker_blocks=probe['worker_blocks'][0], command_vm=changes,
                          **inside(samples, left, right))
    check(len(cases) == 16, 'missing cold view')
    return dict(receipt=receipt, cases=cases)


def contrast(rows):
    # Both ordered pairs must exceed the frozen threshold in BOTH periods.
    results = []
    for a, b in ((0, 1), (3, 2)):
        x, y = rows[f'mapping-{a}-A'], rows[f'mapping-{b}-B']

        def change(group):
            return sum(y[k]['write_sectors'] - x[k]['write_sectors'] for k in group)

        results.append(dict(before_close=change(('setup','held')), retirement=change(('retirement',))))
    return dict(extra_write_sectors=results,
                reproduced=all(min(r.values()) >= 128*2048 for r in results))


def write_crossings(rows):
    """Report acquisition brackets for 10% and 90% of held write sectors."""
    opened = rows[1]
    samples = [opened] + [s for s in rows if s['tag'] == 'held']
    baseline = opened['counters'][6]
    total = samples[-1]['counters'][6] - baseline
    check(total >= 0, 'write counter decreased')
    if not total:
        return []
    crossings = []
    for pct in (10, 90):
        a, b = next((a, b) for a, b in pairwise(samples)
                    if (b['counters'][6] - baseline)*100 >= total*pct)
        crossings.append([max(0, a['start'] - opened['end']), b['end'] - opened['start']])
    return crossings


def mapping(scope):
    plan, failure, receipt = closed_inventory(scope, VIEW, read(scope/'predecessor.json'))
    remote = scope/'remote'
    strong = read(remote/'strong-closure.json')
    check(failure is None and strong['future_grant'] is False
          and read(remote/'review-exit.json')['actual_exit_code'] == 0
          and set(strong['artifact_hashes']) ==
          {p.name for p in remote.iterdir()} - {'strong-closure.json','release.json'}
          and plan['source_plan_sha256'] == PACED
          and sha(scope/'window.py') == plan['runner_sha256']
          and sha(scope/'submit.py') == plan['submit_sha256']
          and sha(HERE/'primary_hint/view.py') == sha(remote/'view.py')
          and sha(HERE/'primary_hint/review_view.py') == sha(remote/'review.py'),
          'storage fixture or release mismatch')
    check(review(remote, VIEW) == read(remote/'review.stdout') == read(scope/'offline-review.json'),
          'independent review mismatch')
    rows = read(remote/'review.stdout')['probes']
    for name, row in rows.items():
        row['held_crossings_ns'] = write_crossings(read(remote/(name+'.stdout')))
    return dict(receipt=receipt, cases=rows, **contrast(rows))


def table(data):
    for control, group in data['history'].items():
        for name, row in group['cases'].items():
            if 'q4-ar' not in name:
                continue
            cells = [control.title()+' '+name[8:], f"{row['wait_ns']/1e6:.2f}",
                     f"{row['longest_union_ns']/1e6:.2f}", f"{row['worker_blocks']/2048:.2f}",
                     f"{row['process_bytes']/2**20:.2f}", f"{row['read_sectors']/2048:.2f}",
                     f"{row['read_ms']/row['read_ios']:.3f}",
                     f"{row['write_sectors']/2048:.2f}–{row['outer_write_sectors']/2048:.2f}",
                     str(row['peak']), f"{row['max_sample_ns']/1e6:.2f}"]
            yield '| '+' | '.join(cells)+' |'
    for name, row in data['mapping']['cases'].items():
        values = [f"{row[g]['write_sectors']/2048:.2f}" for g in ('setup','held','retirement','total')]
        timing = [f'{lo/1e9:.2f}–{hi/1e9:.2f}' for lo, hi in row['held_crossings_ns']]
        yield '| '+' | '.join([name, *values, str(row['total']['writes']),
                                f"{row['setup']['elapsed_ns']/1e9:.2f}", *(timing or ['—','—'])])+' |'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    args = parser.parse_args()
    evidence = args.evidence
    history = {key: waits(evidence/f'g01-unified-ple-{key}-20261213-r1', key)
               for key in CONTROLS}
    data = dict(history=history, mapping=mapping(evidence/'g01-unified-ple-view-20261216-r1'))
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, 'stale or duplicate row '+row)
    print(json.dumps(data, indent=2))
