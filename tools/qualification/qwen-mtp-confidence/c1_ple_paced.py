#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Discriminate launch order from service-time changes in cold Halo C1 runs."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_ple_hint as hint
from primary_hint.timeline import RULES, pace, summarize
from report import check, read, sha

PLAN = '71823219de84a46eae3753ead8a743200332e5068acb45d89c984646ef33cddb'


def observations(remote, data, probes=None):
    rows = {}
    for sequence, step in enumerate(read(remote/'plan.json')['work'][1:], 1):
        key = step['name']
        lines = (remote/(key+'.stderr')).read_text().splitlines()
        samples = [json.loads(v) for v in (remote/(key+'.block.jsonl')).read_text().splitlines()]
        row = summarize(lines, samples)
        sample = data['samples'][key]
        check(row['read_union_ns'] == sample['intervals']['tg_read_ns']
              and row['tg_read_count'] == sample['decode_reads'], 'ticket/worker drift')
        if probes:
            row['launch'] = pace(read(remote/(key+'-pace.json')), samples[0]['start_ns'],
                                 probes[key]['paced_ns'])
        row.update(sequence=sequence, tg_blocks=sample['worker']['tg']['blocks'],
                   tg_write_sectors=sample['tg_disk']['write_sectors'])
        rows[key] = row
    check(len(rows) == 16, 'missing observation')
    return rows


def equal_reads(*groups):
    summary = {}
    for model in ('q4-ar', 'q2-mtp'):
        joined = [v for group in groups for k, v in group.items() if k.startswith('observe-'+model+'-')]
        check(len(joined) == 8*len(groups), 'unmatched groups')
        fields = ('tg_read_signature', 'tg_read_count', 'tg_calls', 'tg_blocks')
        for field in fields:
            check(len({r[field] for r in joined}) == 1, 'inconsistent '+field)
        summary[model] = {field: joined[0][field] for field in fields}
    return summary


def preceding(evidence):
    source = hint.audit(evidence)
    base = evidence/'g01-unified-ple-hint-20261213-r1/remote'
    rows = observations(base, source)
    return dict(observed=rows, window=source['window'], common=equal_reads(rows))


def audit(evidence):
    prior = preceding(evidence)
    data, plan, probes, base = hint.comparison(evidence, 'ple-paced', PLAN, 'ple-hint', hint.PLAN, 'quad')
    here = evidence/'g01-unified-ple-paced-20261213-r1'
    remote = here/'remote'
    check(plan['start_control'] == RULES and sha(here/'window.py') == plan['runner_sha256']
          and sha(here/'submit.py') == plan['submit_sha256'], 'start control or runner drift')
    rows = observations(remote, data, probes)
    data['peak_cpu_mc'] = max(data['peak_cpu_mc'], max(v['launch']['peak_cpu_mc'] for v in rows.values()))
    check(len({v['view_inode'] for v in data['samples'].values()}) == 16 and
          all(v['direct'] == 0 for v in data['samples'].values()), 'cold view reused or direct')
    for label, result in data['results'].items():
        arm = base['results'][label]
        check(arm['device_gain_pct'] >= plan['qualification']['device_gain_pct'], 'device trace gate')
        result['prior_kernel_trace'] = {k: arm[k] for k in ('kernels', 'device_gain_pct', 'attention_ns')}
        result['launch_wait_ns'] = sum(v['launch']['wait_ns'] for k, v in rows.items() if label in k)
        for pair in result['pairs'].values():
            delta = pair['change_ns']
            for phase in ('pp', 'tg'):
                check(delta[phase] == delta[phase+'_wait']+delta[phase+'_remaining'], 'lost time')
    return dict(**data, common=equal_reads(prior['observed'], rows), observed=rows,
                preceding=prior, source_plan=base['window']['plan_sha256'])


def table(data):
    for group, values in [('Unpaced', data['preceding']['observed']), ('Paced', data['observed'])]:
        for label in ('q4-ar', 'q2-mtp'):
            case = [(k, v) for k, v in values.items() if label in k]
            for k, v in sorted(case, key=lambda x: x[1]['sequence']):
                row = [group+' '+k[8:], f"{v['first_mc']/1e3:.2f}", f"{v['before_ns']/1e9:.2f}",
                       f"{v['before_read_sectors']/2**21:.2f}", f"{v['first_tg_mc']/1e3:.2f}",
                       f"{v['read_union_ns']/1e6:.2f}", f"{v['slow']}/{v['tg_calls']}",
                       f"{v['slow_positive']}/{v['slow_witnessed']}" if v['slow_witnessed'] else '—',
                       str(v['tg_inflight_peak']),
                       f"{v['tg_write_sectors']/2048:.2f}", f"{v['max_gap_ns']/1e6:.1f}"]
                yield '| ' + ' | '.join(row) + ' |'
    for label, case in data['results'].items():
        rates = case['rates']
        row = ['Paced rates '+label.upper(), f"{case['launch_wait_ns']/1e9:.2f}"]
        for phase in ('pp', 'tg'):
            r = rates[phase]
            row.extend([f"{median(r['control']):.2f} → {median(r['candidate']):.2f}",
                        f"{r['median_pct']:+.3f}%"])
        row.extend([f"{min(rates['tg']['paired_pct']):+.3f}%", f"{case['pp_blocks_change_pct']:+.3f}%",
                    'Pass' if case['follow_up'] else 'Fail'])
        yield '| ' + ' | '.join(row) + ' |'
        for i, (tag, pair) in enumerate(case['pairs'].items()):
            row = ['Paced pair '+label.upper(), tag, case['order'][2*i:2*i+2]]
            for phase in ('pp', 'tg'):
                row.append(f"{rates[phase]['paired_pct'][i]:+.3f}%")
                for suffix in ('', '_wait', '_remaining'):
                    row.append(f"{pair['change_ns'][phase+suffix]/1e6:+.2f}")
            yield '| ' + ' | '.join(row) + ' |'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    parser.add_argument('--previous-only', action='store_true')
    args = parser.parse_args()
    if args.previous_only and args.check_table:
        parser.error('table requires both windows')
    report = preceding(args.evidence) if args.previous_only else audit(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(report):
            check(lines.count(row) == 1, 'stale or duplicate row '+row)
    print(json.dumps(report, indent=2, sort_keys=True))
