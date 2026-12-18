#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile C8 MTP proposals by user and token frontier. No timing claims."""
import argparse
import json
from pathlib import Path
import re

from c1_attention import release
from q2_ssd_restart import signature
from q2_ssd_rows import PHASES, review_rows, witness
from report import check, read, sha


PLAN = "acc5a02b790208dd903911de47b46a104274750b2def532822c15b094860bdb2"
PREVIOUS = dict(strong_sha256="c993c5e318e21c611a59971364048183c18757c4614e1e873c408adddc81b8cd",
                release_sha256="cbdabb3221b4ed0c1f4809e5c1aa5fb29a73640925e903cd99d906c4097dffa3")
WINDOW = "g01-q2-mtp-ssd-rows-20261216-r2"


def describe(row):
    (group, _, size, _, base, limit, width, configured, seeded, serial, vector,
     _, drafted, accepted, _, _) = row
    if vector:
        mode = 'batch'
    elif serial:
        mode = 'cycle'
    else:
        mode = 'other' if width else 'clipped'
    return dict(group=group, size=size, offset=base-2048, limit=limit, width=width,
                configured=configured, seeded=bool(seeded), mode=mode,
                drafted=drafted, accepted=accepted)


def compare(left, right):
    """Align rows by output position, including steps skipped by acceptance."""
    a, b = [{row[4]: row for row in stream} for stream in (left, right)]
    shared = sorted(a.keys() & b.keys())
    changed = [key for key in shared if a[key][12:14] != b[key][12:14]]
    return dict(shared=len(shared), left_only=len(a)-len(shared), right_only=len(b)-len(shared),
                unmatched=[[describe(side[k]) for k in sorted(side.keys()-other.keys())]
                           for side, other in ((a, b), (b, a))],
                changed=len(changed), first=[describe(side[changed[0]]) for side in (a, b)]
                if changed else None)


def summarize(rows, trial):
    result = {}
    for user, (stream, stats) in enumerate(zip(rows, trial['users'], strict=True)):
        check(len(stream)+stats['accepted'] == 128, 'wrong output count')
        steps = [describe(row) for row in stream]
        result[str(user)] = dict(
            started=steps[0], accepted=stats['accepted'], drafted=stats['drafted'],
            batch_steps=sum(s['mode'] == 'batch' for s in steps),
            anchor_only=[s['offset'] for s in steps if not s['drafted']],
            unseeded=[s['offset'] for s in steps if s['mode'] == 'cycle' and
                      not s['seeded'] and s['limit'] > 1],
            multiple=[s['offset'] for s in steps if s['drafted'] > 1])
    return result


def check_store(files, quota):
    """Accept only the eight private entries and their empty lock."""
    check(len(files) == 9 and files.get('.lie-prefix.lock') == 0, 'private store layout')
    total = 0
    for name, size in files.items():
        if name != '.lie-prefix.lock':
            check(re.fullmatch(r'[0-9a-f]{40}\.kv', name) and type(size) is int and size > 0,
                  'unexpected private entry')
            total += size
    check(total <= quota, 'per-store quota exceeded')
    return total


def check_space(start, end, floor):
    """Compare settled df -B1 readings on the same volume, independently of logical sizes."""
    def volume(text):
        rows = [line.split() for line in text.splitlines() if line.endswith(' /home')]
        check(len(rows) == 1 and len(rows[0]) == 6, 'missing or ambiguous home volume')
        device, capacity, _, free, _, _ = rows[0]
        check(floor <= int(free) <= int(capacity), 'outside storage budget')
        return (device, int(capacity)), int(free)

    before, initial = volume(start)
    after, final = volume(end)
    check(before == after, 'home volume changed')
    return final - initial


def disposal(root, record, storage, final_stores=('q2-growth-store.json', 'q2-16k-hot-store.json')):
    """Reconcile the sealed inventories with the later cleanup, without host access."""
    for step in ('scratch-audit', 'inspect', 'retire', 'confirm', 'space-settled'):
        check((root/(step+'.exit')).read_text().strip() == '0', 'failed storage step '+step)
    policy = read(root/'remote/plan.json')['retention']
    check(policy['stores'] == len(final_stores) and
          policy['stores'] * storage['quota'] <= policy['min_free_bytes'], 'scratch budget')
    check_space((root/'space.log').read_text(), (root/'space-settled.log').read_text(),
                policy['min_free_bytes'])
    audit, before, after = [read(root/(key+'.log')) for key in ('scratch-audit', 'inspect', 'retire')]
    check(audit['disposal_audit'] and audit['stored_files'] == record['hashes']
          and audit['raw_copies'] == 2, 'missing local copies')
    check(read(root/'post-release.json') == read(root/'confirm.log'), 'changed release')
    inventories = audit['inventories']
    check(set(inventories) == set(final_stores), 'private stores')
    total = 0
    for name, digest in inventories.items():
        path = root/'remote'/name
        files = read(path)
        check(sha(path) == digest, 'final inventory')
        total += check_store(files, storage['quota'])
    for receipt in (audit, before, after):
        check(all(receipt[k] == record[k] for k in ('plan_sha256', 'strong_sha256', 'release_sha256'))
              and receipt['registry_sha256'] == read(root/'post-release.json')['registry_sha256']
              and receipt['scratch_bytes'] == total, 'different storage window')
    check(before['mode'] == 'inspect' and before['removed'] == 0
          and before['remaining'] == {'ssd-a': 9, 'ssd-b': 9}
          and after['mode'] == 'retire' and after['removed'] == 16
          and after['remaining'] == {'ssd-a': 1, 'ssd-b': 1}
          and after['verified_hashes'] == before['verified_hashes'] == record['hashes']
          and after['manifest'] == before['manifest'] == inventories, 'disposal receipt')
    return dict(removed=after['removed'], scratch_bytes=total, quota_per_store=storage['quota'])


def report(evidence, verify_storage=False):
    root = evidence / WINDOW
    remote = root / 'remote'
    plan, reviewed, record = release(root, PLAN, PREVIOUS)
    check(reviewed == review_rows(remote, PLAN), 'independent review mismatch')
    storage = read(remote/'storage.json')
    check(storage['before_bytes'] >= plan['retention']['min_free_bytes'] and
          storage['quota'] == plan['retention']['ssd_max_bytes'], 'storage budget')
    trials = reviewed['trials']
    raw, summary = {}, {}
    for key, context, store in PHASES:
        name = 'q2-'+key
        records = list(map(json.loads, (remote/(name+'.jsonl')).read_bytes().splitlines()))
        jobs = [r for r in records if r['event'] == 'job']
        sample = next(r for r in records if r['event'] == 'sample')
        stream = witness((remote/(name+'.stderr')).read_text().splitlines(), jobs, sample)
        raw[key] = stream
        trial = trials[key]
        peak = read(remote/(name+'-exit.json'))['peak_cpu_mc']
        check(0 < peak <= plan['cpu_limit_mc'], 'temperature')
        users = summarize(stream, trial)
        summary[key] = dict(users=users, store=store, capacity=context, peak_cpu_mc=peak,
            ssd_hits=sample['ssd_hits'], computed=sum(r['computed'] for r in trial['users']),
            restored=sum(r['restored'] for r in trial['users']),
            accepted=sum(u['accepted'] for u in users.values()),
            drafted=sum(u['drafted'] for u in users.values()),
            batches=trial['decode_batches'], singles=trial['decode_single_calls'],
            rows=trial['decode_rows'], dispatch=trial['host_dispatch'])
    checks = {}
    for left, right in [('4k-cold', '4k-hot'), ('16k-cold', '16k-hot'),
                        ('16k-cold', 'growth'), ('4k-cold', '16k-cold')]:
        changes = {str(i): compare(a, b)
                   for i, (a, b) in enumerate(zip(raw[left], raw[right], strict=True))}
        pairs = list(zip(signature(trials[left]), signature(trials[right]), strict=True))
        changed_users = [i for i, pair in enumerate(pairs) if pair[0][1:] != pair[1][1:]]
        check(all(changes[str(i)]['changed'] for i in changed_users), 'unexplained count drift')
        checks[left+' / '+right] = dict(
            output_changes=[i for i, (a, b) in enumerate(pairs) if a[0] != b[0]],
            count_changes=changed_users, per_user=changes)
    return dict(window=record, binary=plan['assets']['bench']['sha256'],
                storage=disposal(root, record, storage) if verify_storage else None,
                prompt_sha256=plan['qualification']['physical_sha256'],
                witness_verified=reviewed['witness_verified'],
                restart_count_parity=reviewed['restart_count_parity'],
                trials=summary, comparisons=checks)


def table(data):
    lines = ['| Q2 diagnostic | SSD hits | Computed | Restored | Batches + singles | Decode rows | Accepted / drafted |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for key, _, _ in PHASES:
        row = data['trials'][key]
        lines.append(f"| {key} | {row['ssd_hits']} | {row['computed']} | {row['restored']} | "
                     f"{row['batches']} + {row['singles']} | {row['rows']} | "
                     f"{row['accepted']} / {row['drafted']} |")
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    parser.add_argument('--table', action='store_true')
    parser.add_argument('--verify-storage', action='store_true',
                        help='Also check both private cache disposal receipts after retirement')
    args = parser.parse_args()
    result = report(args.evidence, args.verify_storage)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), 'C8 row table drift')
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
