#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the private G01 C1 batch advice test and its preceding cold controls."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_primary_cold as cold
import c1_reverse as reverse
from c1_attention import matched
from c1_model_order import ORDERS
from c1_paired_waits import compare
from primary_hint.generate import generate
from primary_hint.overlap import bracket, overlap
from primary_hint.service import records, service
from report import check, read, sha

PLAN = '7e27bae7379d7cae66cc8fa93508026ba61054cafe94742644791b4144c53118'
ROWS = 'f6f7c2bba9d4c87bb9001fc06a248242d0f2fa2e9694351939cd333d42b7c36c'


def earlier(evidence):
    source = cold.audit(evidence)
    root = evidence/'g01-unified-ple-cold-20261213-r1/remote'
    result = {}
    for key, details in source['samples'].items():
        lines = (root/(key+'.stderr')).read_text().splitlines()
        _, model, mode, arm, tag = key.split('-')
        times = source['results'][model+'-'+mode]['pairs'][tag][arm+'_ns']
        interval = overlap(lines)
        check(times['pp_wait'] == interval['wait_ns'], 'different preceding wait')
        result[key] = dict(**interval, process_bytes=details['pp_process_read_bytes'],
                           remaining_ns=times['pp_remaining'])
    return result


def charges(remote, key, prompt, enabled, probe):
    lines = (remote/(key+'.stderr')).read_text().splitlines()
    worker = service(lines, prompt, enabled)
    check([worker[phase]['blocks'] for phase in ('pp', 'tg')] == probe['worker_blocks']
          and worker['pp']['advised'] == (28048 if enabled else 0)
          and worker['tg']['advised'] == 0, 'advice or accounting mismatch')
    disk = [json.loads(v) for v in (remote/(key+'.block.jsonl')).read_text().splitlines()]
    check(len(disk) == probe['disk_samples'], 'lost observer sample')
    stage, = records(lines, 'G01_PLE')
    calls = records(lines, 'G01_TG')
    tg_disk = bracket(disk, calls[0][2], calls[-1][3])
    check(tg_disk['read_ios'] > 0, 'no decode read completions')
    temperatures = [v for sample in disk for v in sample['temperatures'].values()]
    return dict(worker=worker, intervals=overlap(lines), disk=bracket(disk, *stage[4:6]),
                tg_disk=tg_disk, max_nvme_mc=max(temperatures, default=None))


def screen(rates, blocks, limit, candidate='hint'):
    check(all(len(xs) == 4 and all(type(n) is int and n >= 0 for n in xs)
              for xs in (blocks['control'], blocks[candidate])), 'invalid sample')
    a, b = [median(blocks[k]) for k in ('control', candidate)]
    check(a > 0, 'invalid block denominator')
    return dict(pp_blocks_change_pct=100*(b/a-1),
                follow_up=rates['timing_pass'] and b*100 <= a*(100+limit))


def comparison(evidence, scope, digest, predecessor, parent, candidate):
    check(candidate in ('hint', 'quad'), 'unexpected candidate')
    plan, ref, base, steps, tokens, probes, record, proof = cold.panel(
        evidence, scope, digest, predecessor, parent, candidate, generate, build='ple-hint-build')
    remote = evidence/('g01-unified-'+scope+'-20261213-r1')/'remote'
    rows = evidence/'g01-unified-ple-residency-20261213-r1/rows.json'
    check(sha(rows) == ROWS and plan['max_worker_block_gain_pct'] == 2, 'reference changed')
    prompt = read(rows)['pp']
    samples, results = {}, {}
    for label, order in ORDERS.items():
        model, mode = label.split('-')
        ids = ref['archived_outputs'][model]
        control, = (w for w in ref['work'] if w['name'] == f'timing-{label}-control-a')
        jobs = {'control': [], candidate: []}
        blocks = {k: [] for k in jobs}
        pairs = {}
        for tag in 'abcd':
            inputs = []
            for arm in jobs:
                key = f'observe-{label}-{arm}-{tag}'
                step = steps[key]
                env = step['env'].copy()
                check(env.pop('G01_PLE_BATCH_HINT') == str(int(arm == 'hint'))
                      and step['argv'][0] == plan['assets']['observed']['path'], 'wrong arm')
                reverse.check_command(dict(step, env=env), control, arm, True)
                job, note = reverse.one_job(remote, key, tokens, mode, ids, ref['expected_counts'][label])
                jobs[arm].append(job)
                obs, details = cold.observation(remote, key, job, note, probes[key], model, plan)
                inputs.append(obs)
                data = charges(remote, key, prompt, arm == 'hint', probes[key])
                check(data['intervals']['wait_ns'] == obs[0]['pp_wait'], 'owner clock')
                blocks[arm].append(data['worker']['pp']['blocks'])
                samples[key] = dict(**data, **details)
            pair = compare(*inputs)
            if candidate == 'hint':
                pair['hint_ns'] = pair.pop('quad_ns')
            pairs[tag] = pair
        rates = matched(jobs['control'], jobs[candidate], ids, plan['qualification'], mode)
        results[label] = dict(order=order, pairs=pairs, rates=rates,
                              **screen(rates, blocks, plan['max_worker_block_gain_pct'], candidate))
    peak = max(s['peak_cpu_mc'] for s in samples.values())
    check(peak <= plan['cpu_limit_mc'] and len({s['direct'] for s in samples.values()}) == 1,
          'thermal or reader mode mismatch')
    return dict(window=record, peak_cpu_mc=peak, proof=proof, samples=samples, results=results,
                promotion=False), plan, probes, base


def audit(evidence):
    data, *_ = comparison(evidence, 'ple-hint', PLAN, 'ple-cold', cold.PLAN, 'hint')
    return dict(data, preceding=earlier(evidence))


def table(data):
    for label, case in data['results'].items():
        for arm in ('control', 'quad'):
            rows = {tag: data['preceding'][f'observe-{label}-{arm}-{tag}'] for tag in 'abcd'}
            budget = 2048e3 / {'q2-mtp': 1700, 'q4-ar': 1800}[label]
            remaining = [r['remaining_ns']/1e6 for r in rows.values()]
            row = ['Residual '+label.upper(), arm, f'{budget:.2f}', f'{min(remaining):.2f}',
                   f'{median(remaining):.2f}', f'{max(remaining):.2f}',
                   f'{median(remaining)-budget:+.2f}']
            yield '| ' + ' | '.join(row) + ' |'
            ordered = sorted(rows, key=lambda tag: rows[tag]['wait_ns'])
            for tag in (ordered[0], ordered[-1]):
                t = rows[tag]
                row = ['Before '+label.upper(), arm, tag, f"{t['process_bytes']/2**20:.2f}"]
                row.extend(f'{t[k]/1e6:.2f}' for k in
                           ('wait_ns', 'lower_ns', 'upper_ns', 'tg_lifetime_ns', 'tg_read_ns'))
                yield '| ' + ' | '.join(row) + ' |'
        rates = case['rates']
        row = ['Advice '+label.upper()]
        for phase in ('pp', 'tg'):
            r = rates[phase]
            row.extend([f"{median(r['control']):.2f} → {median(r['candidate']):.2f}",
                        f"{r['median_pct']:+.3f}%"])
        row.extend([f"{min(rates['tg']['paired_pct']):+.3f}%", f"{case['pp_blocks_change_pct']:+.3f}%",
                    'Pass' if case['follow_up'] else 'Fail'])
        yield '| ' + ' | '.join(row) + ' |'
        for i, (tag, pair) in enumerate(case['pairs'].items()):
            row = ['I/O '+label.upper(), tag, case['order'][2*i:2*i+2]]
            for arm in ('control', 'hint'):
                sample = data['samples'][f'observe-{label}-{arm}-{tag}']
                disk = sample['tg_disk']
                activity = ['Decode I/O '+label.upper(), arm, tag,
                            f"{sample['worker']['tg']['blocks']/2048:.2f}",
                            f"{disk['sectors']/2048:.2f}", str(disk['read_ios']),
                            f"{disk['read_ms']/disk['read_ios']:.3f}",
                            f"{disk['write_sectors']/2048:.2f}", f"{disk['pressure_us']/1000:.2f}",
                            f"{(disk['lead_ns']+disk['lag_ns'])/1e6:.2f}"]
                yield '| ' + ' | '.join(activity) + ' |'
                row.extend([f"{pair[arm+'_ns']['pp_wait']/1e6:.2f}",
                            f"{sample['worker']['pp']['blocks']/2048:.2f}",
                            f"{sample['disk']['sectors']/2048:.2f}",
                            f"{pair[arm+'_ns']['tg_wait']/1e6:.2f}"])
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
