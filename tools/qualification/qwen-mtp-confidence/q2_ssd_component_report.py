#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit the sealed component comparison and the independent private-cache disposal."""
import argparse
from collections import Counter
import json
from pathlib import Path

from c1_attention import release
from q2_ssd_components import CASES, examine
from q2_ssd_row_report import compare, disposal
from q2_ssd_rows import witness
from report import check, read


PLAN = 'b296f20f01f3a863740b5299e0da7db41846dd241f79501ea6cd318230e8b1f7'
WINDOW = 'g01-q2-mtp-ssd-components-20261216-r1'
PREVIOUS = dict(strong_sha256='58259cc3bb20363170df0c29f4a43c6bfc107baff1b2b2d65ea61797edb1eadb',
                release_sha256='422a2a29f876eeb9190e3bbd82ab0eb30de02b7516a32f9b7d76af9a0388791b')
ROLES = {1: 'tokens', 2: 'logits', 3: 'K', 4: 'V', 5: 'conv', 6: 'recurrent',
         7: 'PLE', 8: 'ngram', 9: 'index', 10: 'block keys', 11: 'header',
         12: 'scalar', 13: 'auxiliary', 14: 'scope', 15: 'steering',
         65537: 'positions', 65538: 'predictor residual', 65539: 'predictor hidden'}


def roles(fields):
    return dict(sorted(Counter(ROLES[int(key.split('/')[0])] for key in fields).items()))


def report(evidence, verify_storage=False):
    root = evidence / WINDOW
    remote = root / 'remote'
    plan, reviewed, record = release(root, PLAN, PREVIOUS)
    check(reviewed == examine(remote, PLAN), 'review mismatch')
    storage = read(remote/'storage.json')
    check(storage['method'] == 'FICLONE' and storage['source'] == plan['retention']['source']
          and storage['before_bytes'] >= plan['retention']['min_free_bytes']
          and storage['quota'] == plan['retention']['ssd_max_bytes'], 'storage contract')
    summary, streams = {}, {}
    counts = None
    peak = 0
    for key, context, store, switch in CASES:
        trial = reviewed['trials'][key]
        name = 'q2-'+key
        rows = list(map(json.loads, (remote/(name+'.jsonl')).read_bytes().splitlines()))
        streams[key] = witness((remote/(name+'.stderr')).read_text().splitlines(),
                               [r for r in rows if r['event'] == 'job'],
                               next(r for r in rows if r['event'] == 'sample'))
        status = read(remote/(name+'-exit.json'))
        peak = max(peak, status['peak_cpu_mc'])
        data = read(remote/(name+'-sections.json'))
        for state in data.values():
            current = roles(state['sections'])
            if counts is None:
                counts = current
            check(current == counts, 'changed component set')
        summary[key] = dict(capacity=context, store=store, enabled=switch == '1',
                            computed=sum(user['computed'] for user in trial['users']),
                            prefill_dispatch=trial['host_dispatch']['prefill'],
                            written=trial['writes'], entries=trial['entries'],
                            accepted=sum(user['accepted'] for user in trial['users']),
                            drafted=sum(user['drafted'] for user in trial['users']))
    check(0 < peak <= plan['cpu_limit_mc'], 'temperature')
    check({'tokens', 'K', 'V', 'logits', 'conv', 'recurrent', 'predictor hidden'} <= counts.keys(),
          'missing tensor family')
    comparisons = {}
    for pair, row in reviewed['comparisons'].items():
        by_role = roles([key for group in row['differences'].values() for key in group])
        left, right = pair.split(' / ')
        transitions = {}
        for i, (a, b) in enumerate(zip(streams[left], streams[right], strict=True)):
            delta = compare(a, b)
            if delta['first'] or delta['left_only'] or delta['right_only']:
                transitions[str(i)] = delta
        check(all(str(i) in transitions for i in row['count_changes']), 'unexplained count change')
        comparisons[pair] = dict(changed=by_role, changed_users=row['changed_users'],
            same_identity=row['same_identity'], output_changes=row['output_changes'],
            count_changes=row['count_changes'], transitions=transitions,
            sections_compared=8*sum(counts.values()))
    return dict(window=record, binary=plan['assets']['bench']['sha256'],
                prompt_sha256=plan['qualification']['physical_sha256'],
                sections_per_user=counts, peak_cpu_mc=peak, witness_verified=reviewed['witness_verified'],
                storage=disposal(root, record, storage, ('q2-4k-on-store.json', 'q2-16k-off-store.json'))
                if verify_storage else None, trials=summary, comparisons=comparisons)


def table(data):
    lines = ['| Q2 checkpoint pair | Same identity | Sections compared | Changed sections | Users with different IDs |',
             '| --- | --- | ---: | ---: | ---: |']
    for pair, row in sorted(data['comparisons'].items()):
        same = 'Yes' if row['same_identity'] else 'No'
        lines.append(f"| {pair} | {same} | {row['sections_compared']} | "
                     f"{sum(row['changed'].values())} | {len(row['output_changes'])} |")
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    parser.add_argument('--table', action='store_true')
    parser.add_argument('--verify-storage', action='store_true')
    args = parser.parse_args()
    result = report(args.evidence, args.verify_storage)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), 'component table drift')
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
