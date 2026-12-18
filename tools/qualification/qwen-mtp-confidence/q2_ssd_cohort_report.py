#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the private Halo Q2 C8 SSD window from the local inventory."""
import argparse
import json
from pathlib import Path
from statistics import median

from c1_attention import closed_inventory
from q2_ssd_restart import inspect_trials, review, signature
from report import check, read


PLAN = "45b2123b495ae6faa7b55e6a5f4d9b9c28d875fa9388d030c5b9fb2e8cc751dd"
PREVIOUS = dict(strong_sha256="9bb892da6615157e770ebdf0c61f99a7ab462c56a9157153532d1495f6a4dfb3",
                release_sha256="9873365a5bd3f873475a9506e51455673ebe63b38464ecaa2ce72de96d336906")
WINDOW = "g01-q2-mtp-ssd-c8-20261216-r1"


def summary(trial, reference):
    rows = trial['users']
    fields = ('computed', 'restored', 'accepted', 'drafted', 'prefill_calls')
    facts = {key: sum(row[key] for row in rows) for key in fields}
    for clock in ('read_ns', 'restore_ns'):
        times = [r[clock] for r in rows]
        facts[clock] = dict(min=min(times), median=median(times), max=max(times))
    facts.update({k: v for k, v in trial.items() if k != 'users'})
    pairs = list(zip(signature(trial), signature(reference), strict=True))
    facts['matched_outputs'] = sum(a[0] == b[0] for a, b in pairs)
    facts['changed_counts'] = [user for user, (a, b) in enumerate(pairs) if a[1:] != b[1:]]
    facts['per_user'] = [[r['accepted'], r['drafted']] for r in rows]
    return facts


def report(evidence):
    root = evidence / WINDOW
    remote = root / 'remote'
    plan, failure, record = closed_inventory(root, PLAN, PREVIOUS)
    error = 'q2-ssd-a-hot restart drift'
    check(failure == 'Independent review failed'
          and read(remote/'review-exit.json')['actual_exit_code'] == 1
          and (remote/'review.stderr').read_text().rstrip().endswith('ValueError: '+error)
          and not (remote/'review.stdout').read_bytes(), 'unexpected independent review status')
    try:
        review(remote, PLAN)
    except ValueError as exc:
        check(str(exc) == error, 'different offline error')
    else:
        raise ValueError('lost the frozen negative control')
    observed = inspect_trials(remote, PLAN)
    storage = read(remote/'storage.json')
    check(storage['method'] == 'FICLONE' and storage['source'] == plan['retention']['source']
          and storage['before_bytes'] >= plan['retention']['min_free_bytes']
          and storage['quota'] == plan['retention']['ssd_max_bytes'], 'storage contract')
    strong = read(remote/'strong-closure.json')
    processes = strong['owned_identities']
    check(len(processes) == len({(p['pid'], p['start_ticks']) for p in processes}) == 6,
          'expected a preflight, four model starts and one reviewer')
    check(len(strong['scans']) == 2 and all(
        not scan['kfd'] and not scan['owned_pids'] and not any(scan['groups'].values())
        for scan in strong['scans']), 'retirement scan')
    trials = {}
    stores = []
    peak = 0
    reference = observed['q2-ssd-a-cold']
    for name in (s['name'] for s in plan['work'][1:]):
        status = read(remote/(name+'-exit.json'))
        peak = max(peak, status['peak_cpu_mc'])
        with (remote/(name+'.jsonl')).open() as stream:
            next(stream)
            ready = json.loads(next(stream))
        check(0 < ready['load_to_ready_ns'] <= status['seconds'] * 1e9, 'startup')
        result = summary(observed[name], reference)
        result['load_to_ready_ns'] = ready['load_to_ready_ns']
        stores.append(read(remote/(name+'-store.json')))
        trials[name] = result
    check(0 < peak <= plan['cpu_limit_mc'], 'temperature')
    asset = plan['assets']['bench']
    return dict(window=record, build=asset['identity']['build_id'], binary=asset['sha256'],
                prompt_sha256=plan['qualification']['physical_sha256'], peak_model_cpu_mc=peak,
                same_file_names=all(s.keys() == stores[0].keys() for s in stores),
                original_review_exit=1, review_error=error, passed=False, trials=trials)


def table(data):
    lines = ['| C8 switches | Start | Ready (s) | Computed | SSD tokens | Median read (ms) | Median restore (ms) | Batches + singles | Accepted / drafted |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, trial in data['trials'].items():
        _, _, arm, start = name.split('-')
        flags = 'Off' if arm == 'a' else 'Both'
        lines.append(f"| {flags} | {start} | {trial['load_to_ready_ns']/1e9:.2f} | "
                     f"{trial['computed']} | {trial['restored']} | {trial['read_ns']['median']/1e6:.2f} | "
                     f"{trial['restore_ns']['median']/1e6:.2f} | "
                     f"{trial['decode_batches']} + {trial['decode_single_calls']} | "
                     f"{trial['accepted']} / {trial['drafted']} |")
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    parser.add_argument('--table', action='store_true')
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), 'C8 SSD table drift')
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
