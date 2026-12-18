#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild the C1 MTP SSD receipt after retirement. Reads local evidence only."""
import argparse
import json
from pathlib import Path

from c1_attention import closed_inventory
from q2_ssd_restart import review
from report import check, read, sha


PLAN = "4822e0c3b55cfd416301f595beab560f780b74e014959a07a7e4fab443201109"
PREVIOUS = dict(strong_sha256="a3572204d4b7e781edf27005db78a5db22932a5b09dd39ca42735a8d2413b82e",
                release_sha256="95a6efb2a94a161a6e96f7b3de42b12fa0b02b2fcf73b20d284a40b87e75c9b4")


def report(evidence):
    root = evidence / "g01-q2-mtp-ssd-restart-20261216-r1"
    remote = root / 'remote'
    plan, failure, record = closed_inventory(root, PLAN, PREVIOUS)
    # This one frozen reviewer assumed a fixture-only event list. Preserve its failure.
    error = (remote/'review.stderr').read_text()
    check(failure == 'Independent review failed' and
          read(remote/'review-exit.json')['actual_exit_code'] == 1 and
          error.rstrip().endswith('ValueError: incomplete C1 trial') and
          not (remote/'review.stdout').read_bytes(), 'unexpected original review status')
    receipt = review(remote, PLAN)
    strong = read(remote/'strong-closure.json')
    processes = strong['owned_identities']
    check(len(processes) == len({(p['pid'], p['start_ticks']) for p in processes}) == 8,
          'expected a preflight, six independent model starts and one reviewer')
    check(len(strong['scans']) == 2 and all(
        not scan['kfd'] and not scan['owned_pids'] and not any(scan['groups'].values())
        for scan in strong['scans']), 'retirement scan')
    asset = plan['assets']['bench']
    trials = receipt['trials']
    peak = 0
    for name, result in trials.items():
        status = read(remote/(name+'-exit.json'))
        peak = max(peak, status['peak_cpu_mc'])
        with (remote/(name+'.jsonl')).open() as stream:
            identity, ready = json.loads(next(stream)), json.loads(next(stream))
        check(identity['build_id'] == asset['identity']['build_id']
              and 0 < ready['load_to_ready_ns'] <= status['seconds'] * 1e9, 'startup')
        result['load_to_ready_ns'] = ready['load_to_ready_ns']
        result['last_sampled_read_bytes'] = status['io_samples'][-1][2]
        result['checkpoint_files'] = sorted(k for k, size in read(remote/(name+'-store.json')).items() if size)
    check(0 < peak <= plan['cpu_limit_mc'], 'temperature')
    return dict(window=record, original_review_exit=1, original_error=error.splitlines()[-1],
                offline_review_passed=receipt['passed'], build=asset['identity']['build_id'], binary=asset['sha256'],
                prompt_sha256=plan['qualification']['physical_sha256'], peak_model_cpu_mc=peak,
                distinct_outputs=receipt['distinct_outputs'], trials=trials)


def table(data):
    lines = ['| Policy | Start | Ready (s) | Computed | SSD tokens | Read (ms) | Restore (ms) | Writes | Accepted / drafted |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, trial in data['trials'].items():
        _, _, arm, start = name.split('-')
        lines.append(f"| {arm.upper()} | {start} | {trial['load_to_ready_ns']/1e9:.2f} | "
                     f"{trial['computed']} | {trial['restored']} | {trial['read_ns']/1e6:.2f} | "
                     f"{trial['restore_ns']/1e6:.2f} | "
                     f"{trial['writes']} | {trial['accepted']} / {trial['drafted']} |")
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    parser.add_argument('--table', action='store_true')
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), 'SSD restart table drift')
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
