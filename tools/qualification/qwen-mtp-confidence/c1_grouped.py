#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay uninterrupted model groups with original clocks, inputs and release allocation."""
import argparse
import json
from pathlib import Path
from statistics import median

from c1_attention import matched, release
from c1_long_quad import ARMS, PLAN as FIRST, report as original
from c1_model_order import manifest, timing_names, ORDERS
from c1_reverse import check_command, one_job
from report import check, read, sha

PLAN = '6d2b8961c152bb68097f9417fc52cb3e4591f4f0209e947a495c8102939af3eb'


def snapshots(samples, cursor, *, models=('q2', 'q4')):
    """Count transitions for the requested mappings at identical sampled indices."""
    check(models in (('q2', 'q4'), ('q2',)), 'unexpected mappings')
    check(len(samples) == 2, 'missing observation')
    results = []
    for group in samples:
        check(set(group) == set(models), 'mapping pair')
        counts = {}
        for key in models:
            row = group[key]
            start, duration = row['start_ns'], row['elapsed_ns']
            check(type(start) is int and type(duration) is int and start > cursor and duration > 0,
                  'sample order')
            cursor = start + duration
            check(row['read_bytes_delta'] >= 0, 'sample counter')
            masks = row['masks']
            check(set(masks) == {'prompt', 'decode'}, 'page sample keys')
            for purpose, length in (('prompt', 512), ('decode', 1024)):
                bits = masks[purpose]
                check(isinstance(bits, str) and len(bits) == length and set(bits) <= {'0', '1'},
                      'sample geometry')
            counts[key] = {k: v.count('1') for k, v in masks.items()}
        results.append(counts)
    flips = {}
    for key in models:
        flips[key] = {}
        for kind in ('prompt', 'decode'):
            a, b = [v[key]['masks'][kind] for v in samples]
            flips[key][kind] = dict(gained=sum(x < y for x, y in zip(a, b, strict=True)),
                                    lost=sum(x > y for x, y in zip(a, b, strict=True)))
    return dict(resident=results, transitions=flips,
                sample_read_bytes=[[v[m]['read_bytes_delta'] for m in models] for v in samples]), cursor


def report(evidence, *, run='quad-clock', parent_run='cold-pair', digest=PLAN, orders=ORDERS):
    def folder(suffix):
        return evidence/('g01-unified-'+suffix+'-20261213-r1')

    scope = folder(run)
    parent = folder('long-quad-first2k')
    traced = original(parent, folder('long-quad-build'), folder('ar-tail-first2k'),
                      evidence/'g01-unified-halo-walk256k-20261212-r1')
    ref = read(parent/'plan.json')
    predecessor = folder(parent_run)
    plan, review, record = release(scope, digest, read(predecessor/'post-release.json'))
    remote = scope/'remote'
    sources = ('tokens_sha256', 'expected_counts', 'archived_outputs', 'qualification',
               'model_assets', 'boot_id', 'isa_receipt_sha256')
    check(plan['parent_plan'] == sha(predecessor/'plan.json')
          and plan['reference_plan_sha256'] == sha(parent/'plan.json') == FIRST
          and all(plan[k] == ref[k] for k in sources), 'baseline')
    check(plan['orders'] == orders and [p['name'] for p in plan['work']] ==
          ['preflight-bench', *timing_names(orders)], 'model order')
    bench = plan['assets']['bench']
    check(bench['sha256'] == ref['assets']['bench']['sha256']
          and read(remote/'preflight-bench.stdout') == bench['identity']
          and sha(scope/'offline-review.json') == sha(remote/'review.stdout'), 'replay or binary')
    check(plan['probe_sha256'] == sha(Path(__file__).with_name('c1_residency.py'))
          and plan['page_probes'] == manifest(folder('pages'), folder('ple-residency')/'rows.json', ref),
          'changed page probe')
    check(set(read(remote/'strong-closure.json')['artifact_hashes']) ==
          {f.name for f in remote.iterdir()} - {'strong-closure.json', 'release.json'}, 'inventory')
    tokens = read(remote/'tokens.json')
    cursor = 0
    cases = {}
    for label, order in orders.items():
        key, mode = label.split('-')
        ids, counts = ref['archived_outputs'][key], ref['expected_counts'][label]
        rows, jobs = {}, {}
        control, = (w for w in ref['work'] if w['name'] == f'timing-{label}-control-a')
        for step in plan['work'][1:]:
            name = step['name']
            if not name.startswith('timing-'+label+'-'):
                continue
            arm, letter = name.split('-')[-2:]
            check_command(step, control, arm, False)
            check(step['argv'][0] == bench['path'], 'wrong program')
            lines = (remote/(name+'.stderr')).read_text().splitlines()
            check([s for s in lines if s.startswith('LIE_QWEN_ROW_STORAGE ')] == [
                'LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 '
                'scratch_bytes=0 reader_status=0 close_status=0'], 'unexpected row source')
            job, item = one_job(remote, name, tokens, mode, ids, counts)
            status = read(remote/(name+'-exit.json'))
            observations, cursor = snapshots(status['page_probes'], cursor)
            check(review['snapshots'][name] == observations['resident'], 'page counts')
            tag = arm+'-'+letter
            jobs[tag] = job
            rows[tag] = dict(**item, **observations, tg_ns=job['checkpoint_decode_ns'])
        groups = [[jobs[arm+'-'+suffix] for suffix in 'abcd'] for arm in ARMS]
        rates = matched(*groups, ids, plan['qualification'], mode)
        earlier = traced['results'][label]
        gain = earlier['device_gain_pct']
        verdict = rates['timing_pass'] and gain >= plan['qualification']['device_gain_pct']
        prior = review['workloads'][label]
        check(verdict == prior['passes'] and prior['exact_ids_and_mtp'] and
              gain == prior['device_gain_percent'] == plan['prior_trace_gains'][label],
              'timing or trace disagreement')
        for k in ('pp', 'tg'):
            check(rates[k]['paired_pct'] == prior[k+'_pairs_percent'], 'rate discrepancy')
        cases[label] = dict(**rates, order=order, runs=rows, counts=counts, passed=verdict,
                            prior_trace_gain_pct=gain, prior_pass=earlier['passed'])
    peak = max(read(f)['peak_cpu_mc'] for f in remote.glob('*-exit.json'))
    check(peak <= plan['cpu_limit_mc'] == 100000 and review['streams'] == 16 and
          review['output_ids'] == 2048, 'temperature or sample count')
    return dict(cases=cases, window=record, peak_cpu_mc=peak, trace_plan=FIRST,
                build=plan['source'], binary=bench['sha256'], tokens=plan['tokens_sha256'])


def table(data, *, pair_title='Group', summary_title='Grouped'):
    for label in ORDERS:
        case = data['cases'][label]
        for i, tag in enumerate('abcd'):
            row = [pair_title+' '+label.upper(), tag, case['order'][2*i:2*i+2]]
            for purpose in ('prompt', 'decode'):
                counts = [case['runs'][arm+'-'+tag]['resident'][0][label[:2]][purpose] for arm in ARMS]
                row.append(' / '.join(map(str, counts)))
            for key in ('pp', 'tg'):
                r = case[key]
                row.extend([f"{r['control'][i]:.2f} → {r['candidate'][i]:.2f}",
                            f"{r['paired_pct'][i]:+.3f}%"])
            yield '| ' + ' | '.join(row) + ' |'
        summary = [summary_title+' '+label.upper()]
        for key in ('pp', 'tg'):
            r = case[key]
            summary.extend([f"{median(r['control']):.2f} → {median(r['candidate']):.2f}",
                            f"{r['median_pct']:+.3f}%"])
        summary.extend([str(sum(n > 0 for n in case['pp']['paired_pct']))+'/4',
                        f"{min(case['tg']['paired_pct']):+.3f}%", 'Pass' if case['passed'] else 'Fail'])
        yield '| ' + ' | '.join(summary) + ' |'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    parser.add_argument('--table', action='store_true')
    args = parser.parse_args()
    data = report(args.evidence)
    rows = list(table(data))
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in rows:
            check(lines.count(row) == 1, 'stale or duplicate row ' + row)
    print('\n'.join(rows) if args.table else json.dumps(data, sort_keys=True, indent=2))
