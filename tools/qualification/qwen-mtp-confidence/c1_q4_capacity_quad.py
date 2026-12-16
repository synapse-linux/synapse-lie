#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile normal Q4 AR timings and separate YaRN2 attention witnesses."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import c1_gdn_auto as build
import c1_long_quad as quad
import c1_ple_capacity as capacity
from c1_attention import leaf, release, workload
from report import check, read, sha

RUN = 'g01-q4-quad-capacity-20261216-r1'
PLAN = 'fdd6e8059f21e53c91af5fb12318400f153ea1004cbd38343abd3ed07fc2989f'
REFERENCE = 'g01-unified-long-quad-first2k-20261213-r1'
LABEL = 'q4-ar'


def expected_work(old, label):
    """Keep the original order, environment and clocks, then add one short witness."""
    jobs = [w for w in old['work'] if w['name'] == 'preflight-bench' or '-q4-ar-' in w['name']]
    work = json.loads(json.dumps(jobs).replace(old['label'], label))
    control, candidate = work[-2:]
    check(len(work) == 11 and [control['name'], candidate['name']] ==
          ['trace-q4-ar-control', 'trace-q4-ar-quad'], 'unexpected reference work')
    short = json.loads(json.dumps(control).replace(control['name'], 'trace-q4-ar-short'))
    i = short['argv'].index('--ctx-alloc')+1
    check(short['argv'][i] == '262273' and quad.SWITCH not in short['env'], 'bad short control')
    short['argv'][i] = '4096'
    return work + [short]


def preparation(sample):
    p = sample['preparation']
    check(p['available'] and p['timing_valid'] and not p['tickets'] and not p['io_outstanding']
          and p['submitted'] == p['bound'] == p['consumed'] == 1
          and p['discarded'] == p['io_failures'] == p['cache_hits'] == 0
          and p['prepared_bytes'] == p['consumed_bytes'] == 20971520
          and p['read_calls'] == 32055 and p['read_bytes'] == 32055*320
          and p['observed_wait_ns'] > 0, 'unexpected PLE preparation')
    # observe() samples at readiness observation. Its interval can overlap compute.
    return p['observed_wait_ns']


def unmatched(left, right):
    """Count dispatches by family after matching full signatures including grids."""
    excess = Counter(left) - Counter(right)
    groups = Counter()
    for (name, *_), count in excess.items():
        family = name.split('(')[0].split('<')[0].split('::')[-1].split()[-1]
        groups[family] += count
    return dict(sorted(groups.items()))


def witnesses(remote, tokens, plan, reviewed):
    out, grids, suffixes = {}, {}, {}
    for arm in ('control', 'quad', 'short'):
        name = f'trace-{LABEL}-{arm}'
        n = 4096 if arm == 'short' else 262273
        job = workload(remote, name, tokens, 1, 'ar', yarn2_capacity=n)
        check(job['output_ids'] == plan['archived_outputs']['q4'][:1]
              and job['decode_calls'] == 1 and not job['mtp_drafted_tokens']
              and not job['mtp_accepted_tokens'], 'bad trace answer')
        path = remote/(name+'_kernel_trace.csv')
        kernel = quad.TRIPLE['ar'] if arm == 'control' else quad.LEAVES['ar'][1]
        width = 2048 if arm == 'control' else 1536
        costs = {}
        ns, rows = leaf(path, kernel, (quad.SYMBOLS | set(quad.TRIPLE.values())) - {kernel},
                        grid_x=width, costs=costs)
        grids[arm] = quad.geometry(rows, width)
        suffixes[arm] = quad.decode_trace(path)
        if arm == 'short':
            short = reviewed['short']
            check(short['trace_sha256'] == sha(path) and short['prefill_dispatches'] == len(rows)
                  and short['symbols'][kernel] == dict(calls=12, sum_ns=ns), 'short trace disagreement')
        out[arm] = dict(capacity=n, kernel=kernel, calls=12, attention_ns=ns,
                        prefill_dispatches=len(rows), trace_sha256=sha(path),
                        all_other_kernel_ns=sum(v['ns'] for v in costs.values())-ns)
    changes = {phase: {arm: unmatched(rows[arm], rows[other])
                       for arm, other in [('quad', 'short'), ('short', 'quad')]}
               for phase, rows in [('prefill', grids), ('one_token_suffix', suffixes)]}
    return dict(arms=out, capacity_delta=changes,
                same_other_prefill=grids['quad'] == grids['short'] == grids['control'],
                same_one_token_suffix=suffixes['quad'] == suffixes['short'] == suffixes['control'])


def report(evidence):
    d = evidence/RUN
    remote = d/'remote'
    prev = evidence/capacity.RUN
    prior = read(prev/'post-release.json')
    check(sha(prev/'plan.json') == capacity.PLAN and prior == read(d/'predecessor.json')
          and prior['release_sha256'] == sha(prev/'remote/release.json')
          and prior['strong_sha256'] == sha(prev/'remote/strong-closure.json'), 'broken predecessor')
    plan, sealed, receipt = release(d, PLAN, prior)
    old = read(evidence/REFERENCE/'plan.json')
    check(sha(evidence/REFERENCE/'plan.json') == plan['source_plan'] == quad.PLAN
          and plan['work'] == expected_work(old, RUN) and plan['label'] == RUN
          and plan['capacity_plan_sha256'] == capacity.PLAN and not plan['rehearsal']
          and all(plan[k] == old[k] for k in ('tokens_sha256','expected_counts','model_assets',
                                               'archived_outputs','qualification'))
          and sha(d/'offline-review.json') == sha(remote/'review.stdout')
          and sha(d/'window.py') == plan['runner_sha256']
          and sha(d/'submit.py') == plan['submit_sha256'], 'plan drift')
    base = read(evidence/build.SCOPE/'plan.json')
    asset = plan['assets']['bench']
    proof = evidence/build.BUILD/'proof.json'
    binary = read(proof)['binaries']['bench']
    check(sha(evidence/build.SCOPE/'plan.json') == plan['reference_plan_sha256'] == build.PLAN
          and sha(proof) == base['isa_receipt_sha256'] == plan['isa_receipt_sha256']
          and all(asset[k] == binary[k] == base['assets']['bench'][k]
                  for k in ('sha256','identity','bytes'))
          and asset['identity']['build_id'] == build.SOURCE
          and read(remote/'preflight-bench.stdout') == asset['identity'], 'unverified executable')
    return replay_cell(d, plan, sealed, receipt, old, build.SOURCE, automatic=False)


def replay_cell(d, plan, sealed, receipt, old, source, *, automatic):
    remote = d/'remote'
    tokens = read(remote/'tokens.json')
    ref, = (w for w in old['work'] if w['name'] == 'timing-q4-ar-control-a')
    result = quad.compare_cell(remote, LABEL, tokens, plan, ref, old['expected_counts'],
                               sealed['workloads'][LABEL], source, automatic=automatic)
    check(result['passed'] == sealed['qualified'], 'different decision')
    profiles = witnesses(remote, tokens, plan, sealed)
    peak = max(read(remote/(w['name']+'-exit.json'))['peak_cpu_mc'] for w in plan['work'])
    check(0 < peak <= plan['cpu_limit_mc'], 'temperature limit')
    for arm in quad.ARMS:
        for sample, row in zip('abcd', result['observations'][arm], strict=True):
            name = f'timing-{LABEL}-{arm}-{sample}'
            events = list(map(json.loads, (remote/(name+'.jsonl')).read_text().splitlines()))
            record, = (e for e in events if e['event'] == 'sample')
            identity, = (e for e in events if e['event'] == 'identity')
            check(not identity['diagnostics_enabled'], 'instrumented timing')
            row['ple_observation_ns'] = preparation(record)
    return dict(receipt=receipt, peak_cpu_mc=peak, build=source, binary=plan['assets']['bench']['sha256'],
                gate=plan['qualification'], token_sha256=plan['tokens_sha256'],
                profiles=profiles, result=result)


def table(data, *, automatic=False):
    cell = data['result']
    for i, key in enumerate('abcd'):
        values = [cell['observations'][arm][i]['ple_observation_ns']/1e6 for arm in quad.ARMS]
        for phase in ('pp', 'tg'):
            rates = cell[phase]
            values.extend((rates['control'][i], rates['quad'][i], rates['paired_pct'][i]))
        tag = 'automatic' if automatic else 'current'
        yield f'| {tag} Q4 {key} | '+' | '.join(f'{v:.2f}' for v in values)+' |'
    for arm, x in data['profiles']['arms'].items():
        tag = 'automatic device' if automatic else 'device'
        yield (f"| {tag} Q4 {arm} | {x['capacity']} | {x['kernel']} | {x['calls']} | "
               f"{x['attention_ns']/1e6:.2f} | {x['all_other_kernel_ns']/1e6:.2f} |")


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, 'stale or duplicate row '+row)
    print(json.dumps(data, indent=2))
