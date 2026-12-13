#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce the demand routing observations without publishing profiled rates."""
import argparse
import json
from pathlib import Path
import sys

from review import ORDER, review
from walk.timeline import records, merged_ns
from prefill.replay import read, sha, check_receipts, require, digest

HERE = Path(__file__).resolve().parent
PLAN = 'f71476904d819b7f7a7dd71a9581e645e40e8b7f7fd7564a5db49ff5b70404e0'


def inspect_waits(lines):
    """Reconstruct directly from worker arrays. Use the actual file's sampled state."""
    waits = {g:(a,b) for g,n,_,_,_,_,_,a,b,*_ in records(lines,'G01_WALK',12) if n==16}
    checks = {(g,i):row for g,i,*row in records(lines,'G01_DUAL',7)}
    groups = {g:[] for g in waits}
    for g,i,off,_,before,_,_,t,dt,_,cpu,blocks,_,_ in records(lines,'G01_READ',14):
        a,b,alt,again,chosen = checks.pop((g,i))
        full = 1 if off%4096+320 <= 4096 else 3
        usable = before!=full and again!=full and alt==full and a>0
        require(not chosen or usable,'unexpected routing')
        sample = alt if chosen else again if a else before
        start,end = waits[g]
        groups[g].append(dict(read=(max(start,t),min(end,t+dt)),
                              probe=(max(start,a),min(end,b)),ns=dt,cpu=cpu,
                              missing=sample!=full, blocks=blocks,
                              chosen=chosen, usable=usable,
                              both_missing=bool(a and again!=full and alt!=full)))
    require(len(waits)==512 and not checks, 'ticket coverage')
    details = []
    for depth in range(4):
        total = probe = cold = alone = long_eligible = chosen = cold_blocks = 0
        slow = []
        double_miss = double_span = double_blocks = 0
        for j in range(128):
            g = 129*depth+2+j
            rows = groups[g]
            span = merged_ns(r['read'] for r in rows)
            total += span
            probe += merged_ns(r['probe'] for r in rows)
            cold += merged_ns(r['read'] for r in rows if r['missing'])
            cold_blocks += sum(r['blocks'] for r in rows if r['missing'])
            chosen += sum(r['chosen'] for r in rows)
            both = [r for r in rows if r['both_missing']]
            double_miss += len(both)
            double_span += merged_ns(r['read'] for r in both)
            double_blocks += sum(r['blocks'] for r in both)
            # Direct wait covered only by eligible reads, excluding simultaneous
            # ineligible reads. Scheduling, future hits and clocks could still change.
            alone += span - merged_ns(r['read'] for r in rows if not r['usable'])
            for row in rows:
                if row['ns']>=10_000_000:
                    long_eligible += int(row['usable'])
                    slow.append(dict(position=2048*(depth+1)+j,
                                     **{k:row[k] for k in ('ns','cpu','blocks','chosen',
                                                           'usable','missing','both_missing')}))
        details.append(dict(read_union=total, probe_union=probe, switched=chosen,
                            slow=len(slow),slow_eligible=long_eligible,
                            source_missing_union=cold,source_missing_blocks=cold_blocks,
                            both_missing=double_miss,both_missing_union=double_span,
                            both_missing_blocks=double_blocks,
                            eligible_exclusive_union=alone,long_reads=slow))
    return details


def compare_command(spec, reference, plan):
    name = spec['name']
    arm = name.split('-')[2]
    base = next(v for v in reference['work'] if v['name']=='q4-ar-new-a')
    env = dict(base['env'],G01_PP_REUSE_DIRECTORY=str(Path(plan['alternate']['entry']).parent),
               G01_DUAL=arm)
    args = base['argv'].copy()
    args[0] = plan['assets']['bench']['path']
    for flag,leaf in [('--output',name+'.jsonl'),('--tokens-file','tokens.json')]:
        args[args.index(flag)+1] = str(Path(args[0]).with_name(leaf))
    require(spec == dict(base,name=name,argv=args,env=env),'workload parity')


def replay(run, build, reference):
    plan,result = check_receipts(run,build,reference,HERE)
    remote = run/'remote'
    strong = read(remote/'strong-closure.json')
    status = read(remote/'review-exit.json')
    require(result['plan']==PLAN and strong['failure'] is None and
            status['actual_exit_code']==0 and status['error'] is None and
            status['peak_cpu_mc']<=plan['cpu_limit_mc'],'review exit')
    require(sha(run/'offline-review.json')==sha(remote/'matched-comparison.json'),'offline digest')
    report = review(remote,PLAN)
    require(report==read(run/'offline-review.json'),'review agreement')
    anchor = reference/'remote/q4-ar-new-a.jsonl'
    require(sha(anchor)==read(anchor.parent/'strong-closure.json')['artifact_hashes'][anchor.name],
            'reference outputs')
    outputs = [v['output_ids'] for v in map(json.loads,anchor.read_text().splitlines())
               if v['event']=='job']
    require(digest(outputs)==plan['expected_output_sha256']['ar'],'output anchor')
    runs = []
    previous = read(reference/'plan.json')
    for spec in plan['work'][1:]:
        name = spec['name']
        compare_command(spec,previous,plan)
        raw = list(map(json.loads,(remote/(name+'.jsonl')).read_text().splitlines()))
        require([v['output_ids'] for v in raw if v['event']=='job']==outputs,'retained stream')
        rows = report['cases'][name]
        checks = inspect_waits((remote/(name+'.stderr')).read_text().splitlines())
        for point,detail in zip(rows,checks,strict=True):
            require(all(point[k]==detail[k] for k in point.keys() & detail.keys()),'join')
            require(point['checked']==point['eligible']+point['returned']+detail['both_missing'],
                    'classification')
            point.update(detail)
        runs.append(dict(arm=name.removeprefix('q4-ar-'),points=rows,
                         peak_cpu_mc=read(remote/(name+'-exit.json'))['peak_cpu_mc'],
                         host_dispatch=digest(raw[-2]['kernel_plan'])))
    require([r['arm'] for r in runs]==ORDER,'order')
    result.update(runs=runs, output_sha256=digest(outputs), generated_ids=report['generated_ids'],
                  review=sha(run/'offline-review.json'), scope='diagnostic Q4 AR. Durations in ns.')
    return result


def table(data):
    for run in data['runs']:
        ps = run['points']
        def total(k):
            return sum(p[k] for p in ps)
        def times(k):
            return ' / '.join(f'{p[k]/1e6:.2f}' for p in ps)
        observed = total('checked') > 0
        eligible = total('eligible') if observed else '—'
        both = total('both_missing') if observed else '—'
        portion = f"{total('eligible_exclusive_union')/1e6:.3f}" if observed else '—'
        yield (f"| {run['arm']} | {total('issued')} | {total('missing')} | {eligible} | {both} | "
               f"{total('switched')} | {total('probe_union')/1e6:.3f} | "
               f"{portion} | {times('reader')} | {times('tg')} |")


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('run','build','reference'):
        cli.add_argument(k,type=Path)
    cli.add_argument('--check-table',type=Path)
    cli.add_argument('--table',action='store_true')
    args = cli.parse_args()
    data = replay(args.run,args.build,args.reference)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            require(lines.count(row)==1,'stale or duplicate row')
    print('\n'.join(table(data)) if args.table else json.dumps(data,sort_keys=True,indent=2))
