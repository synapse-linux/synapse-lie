#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay original-file Q4 page observations. No device or model required."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import c1_reverse as reverse
from c1_attention import release, workload
from c1_ple_hint import ROWS
from c1_ple_hold import PLAN as PREVIOUS
from c1_row_clock import reconcile
from ordinary.generate import generate, wrap
from primary_hint.service import records, service, signature
from primary_hint.timeline import pace
from report import check, read, sha

PLAN = '249f32d0e401242e7ade839f97e3658b976672570c31d2b66c93b4015add5461'
HERE = Path(__file__).resolve().parent


def required(rows):
    check(len(rows) == 32055 and sorted(set(rows)) == rows, 'invalid row set')
    return sorted({(320 * i + end) // 4096 for i in rows for end in (0, 319)})


def classify(record, pages, submitted, retired):
    check(len(record) == 18 and all(type(n) is int and n >= 0 for n in record), 'record')
    check(record[2:4] == [len(pages), signature(pages)], 'page set')
    a, b, c, d, e, f = record[4:10]
    check(0 < a <= b <= c <= d <= submitted <= retired <= e <= f, 'survey order')
    counts = record[10:]
    check(len(pages) == sum(counts), 'incomplete page census')
    # Bits 2,1,0 encode observed residency before load, before issue and at exit.
    absent, gained, lost, stable = [sum(counts[i:i+2]) for i in range(0, 8, 2)]
    return dict(transitions=counts, missing_initial=absent+gained,
                still_missing=absent, lost=lost, gained=gained, stayed=stable,
                missing_at_issue=absent+lost, missing_exit=sum(counts[::2]),
                scan_ns=[b-a, d-c, f-e])


def attribution(data, wait, rules):
    if wait < rules['long_wait_ns']:
        return 'short'
    missing = data['missing_at_issue']
    if not missing:
        return 'unexplained'
    for label, key in [('preexisting', 'preexisting_bins'), ('load interval', 'loss_bins')]:
        count = sum(data['transitions'][i] for i in rules[key])
        if count > missing * rules['dominant_fraction']:
            return label
    return 'mixed'


def verify_build(evidence, plan, *, build_name='g01-ple-ordinary-build-20261216-r1',
                 generator=generate, checks=('fixture', 'san')):
    build = evidence/build_name
    proof = read(build/'proof.json')
    asset = plan['assets']['observed']
    check(sha(build/'proof.json') == plan['observer_build_sha256']
          and proof['observed'] == asset['sha256']
          and proof['identity'] == asset['identity']
          and proof['production'] == '281c1011443fea9ceef9bbea6fd06ab64c5dcb62d54cf36cc159901243afcb0b'
          and proof['image'] == 'c9aa645b9bcd7e011798c44166ba65f4474bc27509be2e33c476f20fe6fefe24',
          'wrong image')
    for name in ('reference', 'baseline', 'trial-reader', 'link', 'image', 'info',
                 'relink', *checks):
        check((build/(name+'.exit')).read_text().strip() == '0', name)
    check(generator((HERE.parents[2]/'src/row_reader.c').read_bytes()) ==
          (build/'trial-reader.c').read_text() and
          sha(build/'trial-reader.c') == proof['trial_sha256'], 'reader changed')
    for filename, digest in proof['inputs'].items():
        text = (HERE/'seed_peers'/filename).read_text()
        if filename == 'ple-intervals.c':
            text = wrap(text)
        check(hashlib.sha256(text.encode()).hexdigest() == digest, filename)
    return {k: proof[k] for k in ('observed', 'production', 'image', 'trial_sha256')}


def audit(evidence, *, run='g01-ple-ordinary-20261216-r1', digest=PLAN, previous=PREVIOUS,
          verify=verify_build, capacities=(262273,)*4):
    scope = evidence/run
    remote = scope/'remote'
    plan, review, receipt = release(scope, digest, read(scope/'predecessor.json'))
    files = read(remote/'strong-closure.json')['artifact_hashes']
    check(set(files) == {p.name for p in remote.iterdir()} - {'strong-closure.json','release.json'}
          and plan['source_plan_sha256'] == previous
          and sha(scope/'offline-review.json') == sha(remote/'review.stdout')
          and sha(scope/'window.py') == plan['runner_sha256']
          and sha(scope/'submit.py') == plan['submit_sha256'], 'inventory')
    proof = verify(evidence, plan)
    path = evidence/'g01-unified-ple-hold-20261216-r1/rows.json'
    check(sha(path) == ROWS, 'reference rows changed')
    prompt = read(path)['pp']
    pages = required(prompt)
    steps = plan['work'][1:]
    rules = plan['qualification']
    check(len(steps) == len(review['probes']) == rules['processes'] == 4, 'incomplete series')
    result = {}
    for key, step, capacity in zip('abcd', steps, capacities, strict=True):
        name = step['name']
        expected = [x.replace(steps[0]['name'], name) for x in steps[0]['argv']]
        expected[expected.index('--ctx-alloc')+1] = str(capacity)
        check(name == 'observe-q4-ar-ordinary-'+key and step['env'] == steps[0]['env']
              and step['argv'] == expected,
              'arm mismatch')
        job = workload(remote, name, read(remote/'tokens.json'), 128, 'ar', yarn2_capacity=capacity)
        check(job['output_ids'] == plan['archived_outputs']['q4'] and job['decode_calls'] == 128
              and not job['mtp_drafted_tokens'] and not job['mtp_accepted_tokens'], 'target drift')
        lines = (remote/(name+'.stderr')).read_text().splitlines()
        probe = review['probes'][name]
        worker = service(lines, prompt, False)
        check([worker[k]['blocks'] for k in ('pp', 'tg')] == probe['worker_blocks'], 'block counts')
        summary = reverse.prefill(lines)
        first, tail = reconcile(lines, reverse.owner(lines, job), summary)
        check(first['calls'] == len(prompt) and len(tail) == 128, 'reader accounting')
        stage, = records(lines, 'G01_PLE')
        obs, = records(lines, 'G01_RESIDENCY')
        st = plan['model_assets']['qwen_q4']['stat']
        check(obs == probe['residency'] and obs[:2] == [st['device'], st['inode']], 'source file')
        data = classify(obs, pages, stage[4], records(lines, 'G01_TICKET')[-1][-1])
        wait = max(0, stage[5]-stage[8])
        check(wait == probe['ready_wait_ns'] and stage[5] <= stage[9] and
              stage[4] <= stage[6] <= stage[8] <= stage[9] <= stage[11], 'readiness')
        work = stage[11] - stage[6] - wait
        check(work > 0 and data['scan_ns'][1] + wait + work <= job['checkpoint_prefill_ns'],
              'overlapping or incomplete intervals')
        status = read(remote/(name+'-exit.json'))
        before, after = [status['vm_'+k]['counters'] for k in ('before', 'after')]
        pressure = {k: after[k]-before[k] for k in ('pgscan_direct', 'pgscan_kswapd', 'pswpout')}
        check(min(pressure.values()) >= 0, 'VM counters regressed')
        disk = [json.loads(v) for v in (remote/(name+'.block.jsonl')).read_text().splitlines()]
        pace(read(remote/(name+'-pace.json')), disk[0]['start_ns'], probe['paced_ns'])
        result[key] = dict(**data, pp_ns=job['checkpoint_prefill_ns'], tg_ns=job['checkpoint_decode_ns'],
                           source_of_misses=attribution(data, wait, rules), stage_less_wait_ns=work,
                           wait_ns=wait, reader_ns=first['total_ns'], worker_blocks=worker['pp']['blocks'],
                           cpu_mc=status['peak_cpu_mc'], pressure=pressure, seconds=status['seconds'])
    return dict(receipt=receipt, proof=proof, rules=rules, pages=len(pages), cases=result, promotion=False)


def table(data):
    for name, row in data['cases'].items():
        fields = [name, *(str(row[k]) for k in ('missing_initial', 'lost', 'gained',
                                                'missing_at_issue', 'missing_exit')),
                  f"{row['worker_blocks']/2048:.2f}", f"{row['scan_ns'][1]/1e6:.2f}",
                  f"{row['wait_ns']/1e6:.2f}", f"{row['stage_less_wait_ns']/1e6:.2f}",
                  f"{2048e9/row['pp_ns']:.2f}", f"{128e9/row['tg_ns']:.2f}"]
        yield '| '+' | '.join(fields)+' |'


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    args = parser.parse_args()
    data = audit(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, 'stale or duplicate row '+row)
    print(json.dumps(data, indent=2))
