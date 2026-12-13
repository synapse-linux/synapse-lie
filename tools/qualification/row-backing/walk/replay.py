#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline attribution for the instrumented C1 Q4 reader experiment."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from timeline import timeline, check_preparation, records

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prefill.replay import check_receipts, digest, measure, read, require, sha

PLAN = 'd8f394e451468d6a73422efda5a96a03db8ef2a821756538b0b705549506f89d'
HOST = ('reader','stream','event','launch','copy','sync','other')
ORDER = ('original-a','trial-a','auto-a','auto-b','trial-b','original-b')


def parse_arm(name):
    model, mode, arm, tag = name.split('-')
    require((model, mode) == ('q4','ar') and arm+'-'+tag in ORDER, 'case')
    return arm


def summarize(step, point):
    """Host charges are additive. Graph, CPU and worker clocks overlap them."""
    calls = step['calls']
    pp = step['prefill']
    require(len(calls) == point['calls'] == 128 and not point['changed'] and
            not point['drafted'] and not point['accepted'], 'AR parity')
    require(all(c['emitted'] == c['reserved'] == 1 and not c['skipped'] and
                (c['streams'],c['timed'],c['graph'] is None) ==
                ((1,2,False) if i else (0,0,True))
                for i,c in enumerate(calls)), 'AR dispatch or graph coverage')
    costs = {k:sum(c[k] for c in calls) for k in HOST}
    tickets = [c['ticket'] for c in calls]
    reader = {k:sum(t[k] for t in tickets) for k in
              ('wait','exposed','physical','cold','cold_reads','jobs','blocks','switches')}
    require(0 <= reader['cold'] <= reader['physical'] <= reader['exposed'] <= reader['wait']
            <= costs['reader'] and 0 <= pp['exposed'] <= point['pp_ns'], 'read charges')
    require(step['outside'] >= 0 and sum(costs.values()) + step['outside'] == point['tg_ns'],
            'host balance')
    # The 10 ms marker is descriptive only. Keep the denominator and every charge.
    long = [dict(position=c['position'],reader=c['reader'],physical=c['ticket']['physical'],
                 cold=c['ticket']['cold'],blocks=c['ticket']['blocks'],peak=c['ticket']['max_read'],
                 peak_cpu=c['ticket']['max_cpu']) for c in calls if c['reader'] >= 10_000_000]
    return dict(frontier=calls[0]['position'],outputs=point['outputs'],
                pp=point['pp_ns'],pp_exposed=pp['exposed'],pp_jobs=pp['jobs'],
                pp_reads=pp['reads'],pp_alternate=pp['alternate'],tg=point['tg_ns'],
                host=costs,outside=step['outside'],
                reads=reader,reader_peak=max(c['reader'] for c in calls),long_reads=long,
                graphs=sum(c['timed'] for c in calls),
                graph_span=sum(c['graph'] for c in calls[1:]),cpu=sum(c['cpu'] for c in calls))


def verify_routing(arm, view, steps, storage, plan):
    alt = plan['alternate']
    orig = plan['model_assets']['qwen_q4']['stat']
    expected = (alt['data_stat'][:2]+[0] if arm == 'auto'
                else [orig['device'],orig['inode'],alt['offset']])
    require(view == expected+[alt['length']], 'reader source')
    pp = [s['prefill'] for s in steps]
    primary, alternate = (sum(x[k] for x in pp) for k in ('primary','alternate'))
    if arm == 'trial':
        require(all(p['primary'] + p['alternate'] == p['reads'] for p in pp)
                and primary and alternate and storage == [primary,alternate,
                sum(c['ticket']['jobs'] for s in steps for c in s['calls'])], 'split counters')
    else:
        require(storage is None and not (primary or alternate), 'unexpected split')


def worker_reads(lines, view, steps):
    """Compare the same row at the same logical step across files and orders."""
    origin = view[2]
    positions = {c['ticket']['g']:c['position'] for s in steps for c in s['calls']}
    reads = {}
    for g,_,offset,_,mask,_,_,_,ns,_,cpu,blocks,_,_ in records(lines,'G01_READ',14):
        require(g in positions and (offset-origin)%320 == 0, 'row identity')
        key = positions[g],(offset-origin)//320
        require(key not in reads, 'duplicate physical row')
        cold = mask != (3 if offset%4096+320 > 4096 else 1)
        reads[key] = dict(cold=cold,ns=ns,cpu=cpu,blocks=blocks)
    return reads


def compare_workers(workers):
    keys = sorted({key for reads in workers.values() for key,v in reads.items()
                   if v['ns'] >= 10_000_000})
    summary = {}
    for name,reads in workers.items():
        hot = [v for v in reads.values() if not v['cold']]
        cold = [v for v in reads.values() if v['cold']]
        summary[name] = dict(resident=len(hot),missing=len(cold),
                             resident_max_ns=max((v['ns'] for v in hot), default=None),
                             resident_blocks=sum(v['blocks'] for v in hot),
                             missing_blocks=dict(sorted(Counter(v['blocks'] for v in cold).items())))
    # A row satisfied by the reader cache can be absent in an otherwise matched call.
    cross = [dict(position=k[0],row=k[1],read={n:d.get(k) for n,d in workers.items()})
             for k in keys]
    return dict(by_source=summary,long_row_matches=cross)


def inspect(run, reference, plan, spec, expected, tokens):
    remote = run / 'remote'
    name = spec['name']
    arm = parse_arm(name)
    receipt = measure((remote,reference / 'remote'),spec,'ar',tokens,expected,plan,reader=arm)
    lines = (remote / (name+'.stderr')).read_text().splitlines()
    raw = list(map(json.loads,(remote / (name+'.jsonl')).read_text().splitlines()))
    jobs = [v for v in raw if v['event']=='job']
    view, steps = timeline(lines,jobs)
    check_preparation(steps, [v['preparation'] for v in raw if v['event']=='sample'])
    verify_routing(arm,view,steps,receipt['storage'],plan)
    status = ('status=0 selected=1 reused=1 bytes=102400491520' if arm=='auto' else
              'status=2 selected=0 reused=0 bytes=0')
    require([v for v in lines if v.startswith('LIE_QWEN_ROW_STORAGE ')] ==
            ['LIE_QWEN_ROW_STORAGE '+status+' copy_ns=0 verify_ns=0 scratch_bytes=0 '
             'reader_status=0 close_status=0'], 'binding')
    result = [summarize(step,point) for step,point in zip(steps,receipt['points'],strict=True)]
    return dict(name=name, peak_cpu_mc=receipt['cpu_mc'], host_plan=receipt['host_plan'],
                vm=receipt['host_vm_delta'], points=result), steps, worker_reads(lines,view,steps)


def check_review(run, plan):
    """Only this precise, known failed review is eligible for the offline analysis."""
    remote = run / 'remote'
    review = read(remote / 'review-exit.json')
    require(sha(remote / 'plan.json') == PLAN and
            read(remote / 'strong-closure.json')['failure'] == 'Independent review failed'
            and review['actual_exit_code'] == 1 and review['error'] is None
            and review['peak_cpu_mc'] <= plan['cpu_limit_mc']
            and not (remote / 'matched-comparison.json').exists()
            and sha(remote / 'review.py') == plan['review_sha256'], 'review failure identity')
    error = (remote / 'review.stderr').read_text()
    require("_,arm,tag=name.split('-')" in error
            and error.rstrip().endswith('ValueError: too many values to unpack (expected 3, got 4)'),
            'unexpected reviewer failure')
    report = read(run / 'review-v2.json')
    require(report['plan_sha256'] == PLAN and report['streams'] == 24 and
            report['generated_ids'] == 3072 and sorted(report['cases']) ==
            sorted('q4-ar-'+k for k in ORDER), 'offline review')
    return report


def replay(run, build, reference):
    plan, result = check_receipts(run, build, reference, HERE)
    require([w['name'] for w in plan['work']] == ['preflight-bench'] +
            ['q4-ar-'+k for k in ORDER], 'order')
    report = check_review(run,plan)
    result.update(remote_review_exit=1,offline_review=sha(run / 'review-v2.json'),
                  scope='diagnostic Q4 AR. Durations in ns. No performance qualification.')
    ref = reference / 'remote'
    hashes = read(ref / 'strong-closure.json')['artifact_hashes']
    retained = ref / 'q4-ar-new-a.jsonl'
    cmd = ref / 'q4-ar-new-a-command.json'
    require(sha(retained) == hashes[retained.name] and sha(cmd) == hashes[cmd.name],
            'reference inputs')
    expected = [v['output_ids'] for v in map(json.loads,retained.read_text().splitlines())
                if v['event']=='job']
    tokens = read(run / 'remote/tokens.json')
    require(len(tokens) == 8192 and digest(expected) == plan['expected_output_sha256']['ar'],
            'output anchor')
    runs = []
    workers = {}
    for spec in plan['work'][1:]:
        data,steps,rows = inspect(run,reference,plan,spec,expected,tokens)
        require(steps == report['cases'][spec['name']]['frontiers'], 'offline agreement')
        runs.append(data)
        workers[spec['name'].removeprefix('q4-ar-')] = rows
    result['runs'] = runs
    result['workers'] = compare_workers(workers)
    return result


def table(result):
    for case in result['runs']:
        ps = case['points']
        def values(fn):
            return ' / '.join(f'{fn(p)/1e6:.2f}' for p in ps)
        row = [case['name'].removeprefix('q4-ar-'), values(lambda p:p['pp_exposed']),
               values(lambda p:p['tg']), values(lambda p:p['host']['reader']),
               values(lambda p:p['reads']['cold']), values(lambda p:p['graph_span'])]
        yield '| ' + ' | '.join(row) + ' |'


def check_table(text, result):
    for line in table(result):
        require(text.splitlines().count(line) == 1, 'stale or duplicate row')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run','build','reference'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--check-table',type=Path)
    parser.add_argument('--table',action='store_true')
    args = parser.parse_args()
    result = replay(args.run,args.build,args.reference)
    if args.check_table:
        check_table(args.check_table.read_text(),result)
    print('\n'.join(table(result)) if args.table else json.dumps(result,sort_keys=True,indent=2))
