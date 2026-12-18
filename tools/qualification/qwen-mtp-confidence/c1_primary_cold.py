#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile C1 clocks on fresh private page caches of the original PLE extent."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_long_quad as original
import c1_reverse as reverse
from c1_attention import matched, release
from c1_model_order import LENGTH, ORDERS, ORIGINS, timing_names
from c1_paired_waits import compare, partition
from c1_row_clock import reconcile
from c1_task_replay import PLAN as PREVIOUS
from primary_cold.generate import generate
from report import check, read, sha

PLAN = '4050a8a968d67084e32a5fdb35bd91782fe11740fd5d9d01476ff2d80e7d74c6'
HERE = Path(__file__).resolve().parent


def proof_of_build(build, plan, ref, generator=generate, *,
                   image='ee63c867bd9c938b9cf2da6c3dfac525bc998b00b16d7155c4905d61ee990737',
                   reader='a60f62217a798428b7b05aae2c2bdb1f9b8509e86e5e13f3475f09af0b3be6fb'):
    proof = read(build/'proof.json')
    asset = plan['assets']['observed']
    check(sha(build/'proof.json') == plan['observer_build_sha256']
          and proof['production'] == ref['assets']['bench']['sha256']
          and proof['observed'] == asset['sha256']
          and proof['identity'] == asset['identity'] == ref['assets']['bench']['identity']
          and proof['image'] == image,
          'wrong base or GPU image')
    for folder, files in [('seed_peers', proof['inputs']), ('row_clock', proof['clocks'])]:
        for filename, digest in files.items():
            check(sha(HERE/folder/filename) == digest, filename)
    source = HERE.parents[2]/'src/row_reader.c'
    check(generator(source.read_bytes()) == (build/'trial-reader.c').read_text()
          and sha(build/'trial-reader.c') == proof['trial_sha256']
          and sha(build/'reference.o') == proof['baseline_object'] == reader
          and sha(build/'trial-reader.o') == proof['trial_object'], 'reader changed')
    for name in ('reference', 'baseline', 'trial-reader', 'link', 'relink', 'ctest-ON', 'ctest-OFF'):
        check((build/(name+'.exit')).read_text().strip() == '0', name)
    return {k: proof[k] for k in ('observed', 'production', 'image', 'trial_sha256')}


def cold_record(lines, model, asset):
    records = [json.loads(v.split(' ', 1)[1]) for v in lines if v.startswith('G01_COLD_PRIMARY ')]
    check(len(records) == 1, 'missing or duplicate declaration')
    row = records[0]
    check(isinstance(row, list) and len(row) == 7, 'malformed view record')
    dev, source, inode, offset, length, pages, direct = row
    st = asset['stat']
    check(all(type(n) is int for n in row) and dev == st['device'] and source == st['inode']
          and inode > 0 and inode != source and offset == ORIGINS[model] and length == LENGTH
          and pages*4096 == LENGTH and offset+length <= st['bytes'] and direct in (0, 1),
          'wrong cold source')
    return row


def observation(remote, name, job, note, validated, model, plan):
    lines = (remote/(name+'.stderr')).read_text().splitlines()
    cold = cold_record(lines, model, plan['model_assets']['qwen_'+model])
    calls = reverse.owner(lines, job)
    stage = reverse.prefill(lines)
    first, tail = reconcile(lines, calls, stage)
    check(cold == validated['cold'] and validated['executor_ns'] == note['executor_ns']
          and validated['tickets'] == len(calls)+1 and validated['issued'] ==
          first['calls']+sum(t['calls'] for t in tail), 'review disagrees')
    sample, = [v for v in map(json.loads, (remote/(name+'.jsonl')).read_text().splitlines())
               if v['event'] == 'sample']
    dispatch = sample['prefill_attention_dispatch']
    check(dispatch['exact'] and not dispatch['pending'] and not dispatch['overflowed']
          and dispatch['confirmed_batches'] == 1 and not dispatch['unconfirmed_batches']
          and dispatch['confirmed']['scalar_dense'] == 12
          and dispatch['confirmed']['attention_rows'] == 12*2048, 'attention dispatch')
    details = dict(view_inode=cold[2], direct=cold[-1], reader_ns=first['total_ns'],
                   pp_process_read_bytes=stage['process_io']['read_bytes'],
                   decode_reads=sum(t['calls'] for t in tail),
                   decode_bytes=sum(t['bytes'] for t in tail),
                   peak_cpu_mc=read(remote/(name+'-exit.json'))['peak_cpu_mc'])
    return (partition(job, stage, calls), calls), details


def attribution(pairs):
    """Keep the worst rate pair and its actual elapsed time decomposition."""
    def ratio(tag):
        pair = pairs[tag]
        return pair['control_ns']['tg']/pair['quad_ns']['tg']

    worst = min(pairs, key=ratio)
    delta = pairs[worst]['change_ns']
    saved = [-row['change_ns']['pp_remaining'] for row in pairs.values()]
    check(delta['tg_wait'] + delta['tg_remaining'] == delta['tg'], 'decode partition')
    return dict(pp_remaining_wins=sum(s > 0 for s in saved), pp_remaining_saved_ns=median(saved),
                worst_pair=worst, tg_slowdown_ns=delta['tg'], wait_change_ns=delta['tg_wait'],
                remaining_change_ns=delta['tg_remaining'], stream_change_ns=delta['stream'])


def panel(evidence, scope_name, digest, predecessor, parent, candidate, generator, build=None):
    def folder(suffix):
        return evidence/('g01-unified-'+suffix+'-20261213-r1')

    scope, previous = folder(scope_name), folder(predecessor)
    ref = read(folder('long-quad-reverse')/'plan.json')
    base = original.report(folder('long-quad-first2k'), folder('long-quad-build'),
                           folder('ar-tail-first2k'), evidence/'g01-unified-halo-walk256k-20261212-r1')
    plan, review, record = release(scope, digest, read(previous/'post-release.json'))
    remote = scope/'remote'
    check(set(read(remote/'strong-closure.json')['artifact_hashes']) ==
          {f.name for f in remote.iterdir()} - {'strong-closure.json', 'release.json'}, 'inventory')
    check(plan['parent_plan_sha256'] == sha(previous/'plan.json') == parent
          and plan['reference_plan_sha256'] == sha(folder('long-quad-reverse')/'plan.json') == reverse.PLAN
          and plan['orders'] == ORDERS
          and all(plan[k] == ref[k] for k in ('archived_outputs', 'expected_counts', 'model_assets',
                                               'tokens_sha256', 'boot_id', 'qualification'))
          and plan['tokens_sha256'] == base['tokens_sha256']
          and plan['qualification'] == base['gate']
          and read(remote/'preflight-observed.stdout') == plan['assets']['observed']['identity']
          and sha(scope/'offline-review.json') == sha(remote/'review.stdout'), 'reference drift')
    proof = proof_of_build(folder(build or scope_name+'-build'), plan, ref, generator)
    names = [name.replace('timing-', 'observe-').replace('-quad-', '-'+candidate+'-')
             for name in timing_names()]
    check([w['name'] for w in plan['work']] == ['preflight-observed', *names]
          and set(names) == set(review['probes']) and base['binary'] == proof['production'],
          'unexpected order, reviewer or source')
    steps = {w['name']: w for w in plan['work']}
    tokens = read(remote/'tokens.json')
    return plan, ref, base, steps, tokens, review['probes'], record, proof


def audit(evidence):
    plan, ref, base, steps, tokens, probes, record, proof = panel(
        evidence, 'ple-cold', PLAN, 'quad-quality', PREVIOUS, 'quad', generate)
    remote = evidence/'g01-unified-ple-cold-20261213-r1/remote'
    samples, results = {}, {}
    for label, order in ORDERS.items():
        model, mode = label.split('-')
        ids = ref['archived_outputs'][model]
        control, = (w for w in ref['work'] if w['name'] == f'timing-{label}-control-a')
        jobs = {'control': [], 'quad': []}
        pairs = {}
        for tag in 'abcd':
            inputs = []
            for arm in jobs:
                key = f'observe-{label}-{arm}-{tag}'
                step = steps[key]
                reverse.check_command(step, control, arm, True)
                check(step['argv'][0] == plan['assets']['observed']['path'], 'wrong observer')
                job, note = reverse.one_job(remote, key, tokens, mode, ids, ref['expected_counts'][label])
                jobs[arm].append(job)
                obs, samples[key] = observation(remote, key, job, note, probes[key], model, plan)
                inputs.append(obs)
            pair = compare(*inputs)
            pair['per_call'] = {}
            for key, total in [('reader_ns', 'tg_wait'), ('stream_ns', 'stream')]:
                changes = [b[key]-a[key] for a, b in zip(inputs[0][1], inputs[1][1], strict=True)]
                check(sum(changes) == pair['change_ns'][total], 'call deltas')
                pair['per_call'][key] = dict(higher=sum(v > 0 for v in changes),
                                              median_ns=median(changes), max_ns=max(changes))
            pairs[tag] = pair
        rates = matched(jobs['control'], jobs['quad'], ids, plan['qualification'], mode)
        results[label] = dict(order=order, pairs=pairs, rates=rates, attribution=attribution(pairs),
                              earlier_device_gain_pct=base['results'][label]['device_gain_pct'])
    peak = max(s['peak_cpu_mc'] for s in samples.values())
    check(peak <= plan['cpu_limit_mc'] and len({s['direct'] for s in samples.values()}) == 1,
          'thermal or reader mode mismatch')
    return dict(window=record, peak_cpu_mc=peak, proof=proof, samples=samples, results=results,
                page_count=LENGTH//4096, promotion=False)


def table(data):
    for label, case in data['results'].items():
        rates = case['rates']
        row = ['Cold '+label.upper()]
        for phase in ('pp', 'tg'):
            r = rates[phase]
            row.extend([f"{median(r['control']):.2f} → {median(r['candidate']):.2f}",
                        f"{r['median_pct']:+.3f}%"])
        row.extend([f"{min(rates['tg']['paired_pct']):+.3f}%", 'Pass' if rates['timing_pass'] else 'Fail'])
        yield '| ' + ' | '.join(row) + ' |'
        a = case['attribution']
        row = ['Cold clocks '+label.upper(), str(a['pp_remaining_wins'])+'/4',
               f"{a['pp_remaining_saved_ns']/1e6:.2f}", a['worst_pair']]
        row.extend(f'{a[key]/1e6:+.2f}' for key in
                   ('tg_slowdown_ns', 'wait_change_ns', 'remaining_change_ns', 'stream_change_ns'))
        worst = case['pairs'][a['worst_pair']]
        row.extend(f"{worst['per_call'][k]['higher']}/{worst['calls']}" for k in ('reader_ns', 'stream_ns'))
        yield '| ' + ' | '.join(row) + ' |'
        for i, (tag, pair) in enumerate(case['pairs'].items()):
            row = ['Cold pair '+label.upper(), tag, case['order'][2*i:2*i+2]]
            for phase in ('pp', 'tg'):
                for suffix in ('_wait', '_remaining'):
                    a, b = [pair[arm+'_ns'][phase+suffix]/1e6 for arm in ('control', 'quad')]
                    row.append(f'{a:.2f} → {b:.2f}')
            row.append(str(len(pair['different_reservations'])))
            yield '| ' + ' | '.join(row) + ' |'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    args = parser.parse_args()
    report = audit(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(report):
            check(lines.count(row) == 1, 'stale or duplicate row '+row)
    print(json.dumps(report, indent=2, sort_keys=True))
