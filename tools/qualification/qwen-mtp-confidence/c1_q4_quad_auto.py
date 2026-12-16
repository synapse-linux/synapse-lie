#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare the release-capacity Q4 C1 default against the three-head opt-out."""
from argparse import ArgumentParser
import json
from pathlib import Path

import c1_q4_capacity_quad as direct
import c1_q4_quad_quality as qa
from c1_attention import release
from c1_long_quad import SWITCH, arm_env
from report import check, read, sha

BUILD = 'g01-q4-quad-auto-build-20261216-r1'
SOURCE = 'a34d51395012683be63ccb0a3b01f91e910609e8'
RUN = 'g01-q4-quad-auto-20261216-r1'
PLAN = '78c006b30825ba15cb1852b9d5c8502f8fd747df0c2ec175cfff076d5f6d09e0'


def automatic_work(original):
    """Only alter the stage, the default arm and explicit opt-out."""
    work = json.loads(json.dumps(original).replace(direct.RUN, RUN))
    for step in work[1:]:
        name, env = step['name'], step['env']
        if name == 'trace-q4-ar-short':
            check(SWITCH not in env, 'different short witness')
            continue
        arm = name.split('-')[3]
        base = {k: v for k, v in env.items() if k != SWITCH}
        check(env == arm_env(base, arm), 'different reference environment')
        step['env'] = arm_env(base, arm, automatic=True)
    return work


def report(evidence):
    forced = qa.report(evidence)
    d, prev = evidence/RUN, evidence/direct.RUN
    plan, sealed, receipt = release(d, PLAN, forced['window'])
    parent = read(prev/'plan.json')
    check(forced['qualified'] and plan['label'] == RUN and not plan['rehearsal']
          and sha(prev/'plan.json') == plan['reference_forced_plan'] == direct.PLAN
          and plan['reference_quality_plan'] == qa.PLAN
          and plan['work'] == automatic_work(parent['work']), 'automatic protocol drift')
    for key in ('model_assets', 'archived_outputs', 'tokens_sha256', 'expected_counts',
                'qualification', 'orders', 'review_sha256', 'cpu_limit_mc', 'time_limit_s'):
        check(plan[key] == parent[key], 'different comparison ' + key)
    path = evidence/BUILD/'proof.json'
    proof = read(path)
    asset = plan['assets']['bench']
    check(sha(path) == plan['isa_receipt_sha256'] and proof['build'] == SOURCE
          and proof['prior'] == parent['assets']['bench']['sha256']
          and proof['audit']['images'] == proof['audit']['identical_allocated']['.text'] == 47
          and proof['audit']['identical_allocated']['.rodata'] == 47
          and proof['audit']['normalized_dynamic_symbols_equal']
          and all(proof['binaries']['bench'][k] == asset[k] for k in ('identity', 'sha256', 'bytes'))
          and asset['identity'] == dict(parent['assets']['bench']['identity'], build_id=SOURCE)
          and read(d/'remote/preflight-bench.stdout') == asset['identity']
          and sha(d/'offline-review.json') == sha(d/'remote/review.stdout')
          and sha(d/'window.py') == plan['runner_sha256']
          and sha(d/'submit.py') == plan['submit_sha256'], 'unverified automatic executable')
    data = direct.replay_cell(d, plan, sealed, receipt, parent, SOURCE, automatic=True)
    data.update(prior_plan=direct.PLAN, quality_plan=qa.PLAN, matched_device_text=47,
                build_receipt_sha256=sha(path), hip=proof['hip'], prior_hip=proof['prior_hip'],
                changed_sections=proof['audit']['changed_sections'])
    return data


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--check-table', type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in direct.table(data, automatic=True):
            check(lines.count(row) == 1, 'stale or duplicate row '+row)
    print(json.dumps(data, indent=2))
