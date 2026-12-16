#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay a diagnostic Q4 AR first prompt with and without a delayed cold handoff."""
import argparse
from itertools import pairwise
import json
from pathlib import Path

from c1_attention import release, workload
from c1_long_quad import decode_accounting
from c1_ple_hint import ROWS, charges
from c1_ple_paced import PLAN as PACED
from c1_ple_storage import inside
from c1_primary_cold import observation, proof_of_build
from cold_hold.generate import generate
from primary_hint.service import records
from primary_hint.timeline import PART, RULES, pace
from report import check, read, sha

PLAN = 'df0baea51a7b923f69d14fb9fe3f45cd79292a24c279223621af63cf398936f4'
BASE = 'b3b91d6f0ba6c4967726a7af1f62425a20789f842451b5ba25b0649dbd7cdbf3'
ORDER = ('immediate-a', 'hold-a', 'hold-b', 'immediate-b')


def minimum_writes(samples, left, right):
    """Whole samples give a lower bound independent of read activity."""
    inner = [s for s in samples if left <= s['start_ns'] <= s['end_ns'] <= right]
    counts = [s['block'][PART]['write_sectors'] for s in inner]
    check(len(counts) >= 2 and all(type(n) is int and n >= 0 for n in counts)
          and all(a['end_ns'] <= b['start_ns'] for a, b in pairwise(inner))
          and all(x <= y for x, y in pairwise(counts)), 'hold counters')
    return counts[-1]-counts[0]


def during_hold(samples, opened, handed, delayed, seconds):
    """An immediate launch has no measurable hold."""
    check(0 < opened <= handed and (handed-opened >= seconds*10**9) == delayed, 'delay')
    return minimum_writes(samples, opened, handed) if delayed else None


def evaluate(rows, rule):
    check(tuple(rows) == ORDER and rule['pairs'] == 2, 'missing ABBA arm')
    results = {}
    for pair in ('a', 'b'):
        a, b = rows['immediate-'+pair], rows['hold-'+pair]
        saved = a['wait_ns']-b['wait_ns']
        tests = dict(immediate_overlap=a['wait_inner'] >= 2048*rule['immediate_wait_inner_mib_min'],
                     setup=b['setup_inner'] >= 2048*rule['hold_setup_inner_mib_min'],
                     quiet_wait=b['wait_outer'] <= 2048*rule['hold_wait_outer_mib_max'],
                     wait_delta=saved >= rule['wait_delta_ns_min'])
        results[pair] = dict(tests=tests, wait_saved_ns=saved, passed=all(tests.values()))
    return dict(pairs=results, reproduced=all(p['passed'] for p in results.values()))


def measure(remote, plan, step, probe, prompt, tokens):
    name = step['name']
    delayed = '-hold-' in name
    job = workload(remote, name, tokens, 128, 'ar', release_geometry=True)
    check(job['output_ids'] == plan['archived_outputs']['q4'] and job['decode_calls'] == 128
          and not job['mtp_drafted_tokens'] and not job['mtp_accepted_tokens'], 'target drift')
    events = [json.loads(v) for v in (remote/(name+'.jsonl')).read_text().splitlines()]
    sample, = [v for v in events if v['event'] == 'sample']
    note = decode_accounting(job, sample['decode_service'])
    (times, _), details = observation(remote, name, job, note, probe, 'q4', plan)
    data = charges(remote, name, prompt, False, probe)
    lines = (remote/(name+'.stderr')).read_text().splitlines()
    samples = [json.loads(v) for v in (remote/(name+'.block.jsonl')).read_text().splitlines()]
    launch = pace(read(remote/(name+'-pace.json')), samples[0]['start_ns'], probe['paced_ns'])
    (opened, handed), = records(lines, 'G01_VIEW_HOLD')
    stage, = records(lines, 'G01_PLE')
    left, right = stage[8:10]
    check((opened, handed) == (probe['view_open_ns'], probe['view_handoff_ns'])
          and handed <= stage[4] <= left <= stage[5] <= right <= stage[11]
          and right-left == times['pp_wait'] == data['intervals']['wait_ns']
          and not details['direct'] and not data['worker']['pp']['advised'], 'timeline')
    setup = during_hold(samples, opened, handed, delayed, plan['qualification']['hold_seconds'])
    wait = inside(samples, left, right)
    exit_info = read(remote/(name+'-exit.json'))
    seconds = exit_info['seconds']
    check(seconds*1e9 >= handed-opened+times['pp']+times['tg'], 'missing process cost')
    before, after = [exit_info['vm_'+k]['counters'] for k in ('before', 'after')]
    pressure = {k: after[k]-before[k] for k in ('pgscan_direct', 'pswpout')}
    check(min(pressure.values()) >= 0, 'VM counters regressed')
    return dict(pace_ns=launch['wait_ns'], hold_ns=handed-opened, setup_inner=setup,
                before_submit_inner=minimum_writes(samples, opened, stage[4]),
                handoff_to_submit_ns=stage[4]-handed, wait_ns=times['pp_wait'],
                wait_inner=wait['write_sectors'], wait_outer=wait['outer_write_sectors'],
                read_lower_ns=data['intervals']['lower_ns'], read_ios=wait['read_ios'],
                read_ms=wait['read_ms'], worker_blocks=data['worker']['pp']['blocks'],
                pp_ns=times['pp'], tg_ns=times['tg'], ready_ns=job['load_to_ready_ns'],
                command_seconds=seconds, pressure=pressure, cpu_mc=details['peak_cpu_mc'])


def audit(evidence):
    scope = evidence/'g01-unified-ple-hold-20261216-r1'
    remote = scope/'remote'
    plan, review, receipt = release(scope, PLAN, read(scope/'predecessor.json'))
    strong = read(remote/'strong-closure.json')
    check(set(strong['artifact_hashes']) == {p.name for p in remote.iterdir()} -
          {'strong-closure.json','release.json'} and strong['future_grant'] is False
          and sha(scope/'offline-review.json') == sha(remote/'review.stdout')
          and sha(scope/'window.py') == plan['runner_sha256']
          and sha(scope/'submit.py') == plan['submit_sha256'], 'incomplete inventory')
    ref = evidence/'g01-unified-gdn-q2-automatic-20261216-r1/plan.json'
    build = evidence/'g01-unified-ple-hold-build-20261216-r1'
    check(sha(ref) == BASE and sha(scope/'rows.json') == ROWS
          and plan['source_plan_sha256'] == PACED and plan['start_control'] == RULES, 'reference')
    proof = proof_of_build(build, plan, read(ref), generate,
                           image='c9aa645b9bcd7e011798c44166ba65f4474bc27509be2e33c476f20fe6fefe24',
                           reader='ad211488a727e9e62a013da1a71b3519507c9b5762c285f3235a181758bc7b03')
    prompt = read(scope/'rows.json')['pp']
    tokens = read(remote/'tokens.json')
    steps = plan['work'][1:]
    check(len(prompt) == 32055 and len(steps) == len(review['probes']) == 4, 'incomplete input')
    rows = {}
    for suffix, step in zip(ORDER, steps, strict=True):
        name = step['name']
        check(name == 'observe-q4-ar-'+suffix
              and step['env'] == dict(steps[0]['env'], G01_VIEW_HOLD=str(int(suffix.startswith('hold'))))
              and step['argv'] == [x.replace(steps[0]['name'], name) for x in steps[0]['argv']],
              'arm mismatch')
        rows[suffix] = measure(remote, plan, step, review['probes'][name], prompt, tokens)
    return dict(receipt=receipt, proof=proof, rules=plan['qualification'], cases=rows,
                **evaluate(rows, plan['qualification']), promotion=False)


def table(data):
    for name, row in data['cases'].items():
        setup = row['setup_inner']
        fields = [name, f"{row['pace_ns']/1e9:.2f}", f"{row['hold_ns']/1e9:.3f}",
                  '—' if setup is None else f'{setup/2048:.2f}',
                  f"{row['handoff_to_submit_ns']/1e9:.3f}", f"{row['before_submit_inner']/2048:.2f}",
                  f"{row['wait_inner']/2048:.2f}–{row['wait_outer']/2048:.2f}",
                  f"{row['wait_ns']/1e9:.3f}", f"{row['pp_ns']/1e9:.3f}",
                  f"{2048e9/row['pp_ns']:.2f}", f"{128e9/row['tg_ns']:.2f}",
                  f"{row['command_seconds']:.2f}"]
        yield '| '+' | '.join(fields)+' |'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    args = parser.parse_args()
    data = audit(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, 'stale or duplicate row '+row)
    print(json.dumps(data, indent=2))
