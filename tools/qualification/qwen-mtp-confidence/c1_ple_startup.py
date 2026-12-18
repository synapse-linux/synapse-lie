#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile staged construction with the original-file Q4 first ticket."""
from argparse import ArgumentParser
import json
from pathlib import Path

import c1_ple_ordinary as ordinary
from primary_hint.service import records
from report import check, read, sha
from startup.check import stages
from startup.generate import generate, header, WRAPPERS

PLAN = 'bc4865c38b268df450dfc9b965d910768f04f2947af422c25d8abd23d43ffa79'
RUN = 'g01-ple-startup-20261216-r1'
BUILD = 'g01-ple-startup-build-20261216-r1'
HERE = Path(__file__).resolve().parent


def verify(evidence, plan):
    proof = ordinary.verify_build(evidence, plan, build_name=BUILD, generator=generate,
                                  checks=('startup', 'ctest-ON', 'ctest-OFF'))
    root = evidence/BUILD
    source = read(root/'proof.json')
    checks = source['clocks']
    original = evidence/'g01-unified-ple-hold-20261216-r1/rows.json'
    check(checks['startup'] == sha(HERE/'startup/startup.c') and
          checks['generator'] == sha(HERE/'startup/generate.py') and
          checks['indices'] == sha(root/'indices.inc') and
          header(original.read_bytes()) == (root/'indices.inc').read_text() and
          set(WRAPPERS) <= set(source['wrappers']), 'altered observer')
    check((HERE/'startup/check.py').read_text() in (evidence/plan['label']/'review.py').read_text(),
          'reviewer changed')
    return dict(**proof, observer=checks['startup'], page_indices=checks['indices'])


def audit(evidence, *, run=RUN, digest=PLAN, previous=ordinary.PLAN,
          prior_run='g01-ple-ordinary-20261216-r1', capacities=(262273,)*4):
    result = ordinary.audit(evidence, run=run, digest=digest, previous=previous, verify=verify,
                            capacities=capacities)
    remote = evidence/run/'remote'
    plan = read(remote/'plan.json')
    prior = read(evidence/prior_run/'plan.json')
    expected = json.loads(json.dumps(prior['work']).replace(prior['label'], run))
    for arm, capacity in zip(expected[1:], capacities, strict=True):
        argv = arm['argv']
        argv[argv.index('--ctx-alloc')+1] = str(capacity)
    check(sha(evidence/prior_run/'plan.json') == previous and plan['work'] == expected
          and all(plan[k] == prior[k] for k in ('tokens_sha256','archived_outputs',
                  'model_assets','start_control','expected_counts')), 'changed conditions')
    probes = read(remote/'review.stdout')['probes']
    for key, row in result['cases'].items():
        name = 'observe-q4-ar-ordinary-'+key
        lines = (remote/(name+'.stderr')).read_text().splitlines()
        census, = records(lines, 'G01_RESIDENCY')
        trace = stages(records(lines, 'G01_LOAD'), census, records(lines, 'G01_TICKET')[0][4])
        check(trace == probes[name]['startup'], 'independent review mismatch')
        check(trace[-1][11]-trace[0][11] <= row['pressure']['pgscan_kswapd'] and
              trace[-1][12]-trace[0][12] <= row['pressure']['pgscan_direct'], 'pressure drift')
        row['stage_samples'] = trace
        row['added_probe_ns'] = sum(s[3]-s[2] for s in trace)
    result['schema'] = ['number', 'phase', 'begin_ns', 'end_ns', 'missing', 'lost', 'gained',
                        'other_missing', 'other_lost', 'other_gained', 'available_kib',
                        'kswapd_scans', 'direct_scans', 'model_fadvise', 'overlap',
                        'overlap_dontneed', 'memory_drop_calls', 'hip_malloc_bytes',
                        'hip_host_malloc_bytes']
    return result


def table(data):
    for key, case in data['cases'].items():
        points = case['stage_samples']
        fields = [key] + [str(v[4]) for v in points]
        fields += [str(points[-1][11]-points[0][11]), f"{case['wait_ns']/1e6:.2f}",
                   f"{2048e9/case['pp_ns']:.2f}"]
        yield '| startup '+' | '.join(fields)+' |'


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
