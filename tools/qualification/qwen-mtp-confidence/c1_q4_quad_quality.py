#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile current full-capacity Q4 AR task answers with both retained arms."""
from argparse import ArgumentParser
import json
from pathlib import Path

import c1_q4_capacity_quad as timing
import c1_task_replay as tasks
from c1_attention import release
from report import check, read, sha

RUN = 'g01-q4-quad-capacity-quality-20261216-r1'
PLAN = '26607952e0a04bde7a84134ade2374f3bf9ebf1e4cab3aa6bcd2f47b4f6c9513'
REFERENCE = 'g01-unified-quad-quality-20261213-r1'


def verify_environment(step, label, arm, bench, *, automatic=False):
    same, = [w for w in bench['work'] if w['name'] == f'timing-{label}-{arm}-a']
    env = same['env'].copy()
    base = {k: v for k, v in env.items() if k != timing.quad.SWITCH}
    check(env.pop('LIE_BENCH_FORCE_SNAPSHOT') == '1' and env == step['env']
          and same['env'] == timing.quad.arm_env(base, arm, automatic=automatic),
          'different Q4 selection')


def agreement(pair):
    return pair['passes'] == [3, 3] and all(
        set(pair[k]) == set(tasks.TASKS) for k in ('identical_visible', 'identical_counts'))


def report(evidence):
    return replay(evidence, timing, timing.build, RUN, PLAN, automatic=False)


def replay(evidence, comparison, build, run, signature, *, automatic):
    measured = comparison.report(evidence)
    base = tasks.report(evidence)
    d = evidence/run
    remote = d/'remote'
    plan, review, record = release(d, signature, measured['receipt'])
    old = read(evidence/REFERENCE/'plan.json')
    bench = read(evidence/comparison.RUN/'plan.json')
    check(plan['label'] == run and not plan['rehearsal']
          and plan['parent_plan'] == plan['bench_plan'] == comparison.PLAN
          and plan['reference_quality_plan'] == tasks.PLAN
          and plan['assets']['driver']['sha256'] == old['assets']['driver']['sha256'],
          'different quality protocol')
    for key in ('model_assets', 'fixture_plan', 'reference_inputs', 'reference_tokens',
                'tokens_sha256', 'grader_sha256', 'cpu_limit_mc', 'time_limit_s'):
        check(plan[key] == old[key], 'different fixture ' + key)
    proof_path = evidence/build.BUILD/'proof.json'
    proof = read(proof_path)
    check(sha(proof_path) == plan['build_proof_sha256'] == bench['isa_receipt_sha256']
          and sha(remote/'review.stdout') == sha(d/'offline-review.json')
          and sha(d/'window.py') == plan['runner_sha256'] and sha(d/'submit.py') == plan['submit_sha256']
          and sha(Path(tasks.score.__file__)) == plan['grader_sha256']
          and read(remote/'preflight-server.stdout') == proof['binaries']['server']['identity']
          == plan['assets']['server']['identity'], 'unverified quality build')
    names = [s['name'] for s in old['work'][1:3]]
    check([s['name'] for s in plan['work']] == ['preflight-server', *names]
          and set(review['cases']) == set(names), 'quality coverage')

    def check_arm(step, label, arm):
        verify_environment(step, label, arm, bench, automatic=automatic)

    result = tasks.replay_cases(remote, plan, review, record, bench, proof, build.SOURCE,
                                (timing.LABEL,), timing.quad.ARMS, check_arm)
    current = result['cases'][timing.LABEL]
    previous = base['cases'][timing.LABEL]
    comparisons = {}
    for arm in timing.quad.ARMS:
        pair = tasks.compare(previous[arm], current[arm])
        comparisons[arm] = {k: pair[k] for k in ('passes', 'identical_visible', 'identical_counts', 'regressions')}
    result.update(retained=comparisons, bench_plan=comparison.PLAN, reference_plan=tasks.PLAN,
                  qualified=measured['result']['passed'] and agreement(current)
                  and all(agreement(pair) for pair in comparisons.values()))
    return result


def automatic_report(evidence):
    import c1_q4_quad_auto as candidate
    return replay(evidence, candidate, candidate, 'g01-q4-quad-auto-quality-20261216-r1',
                  'c282b15243a3b5d8930705d572f1d0a9c752b9c0292c391cf0ac0ad8c26696bf', automatic=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--automatic', action='store_true', help='Verify the opt-out and automatic pair')
    args = parser.parse_args()
    data = automatic_report(args.evidence) if args.automatic else report(args.evidence)
    print(json.dumps(data, indent=2))
