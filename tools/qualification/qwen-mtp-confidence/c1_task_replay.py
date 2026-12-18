#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay sealed original Q2 and Q4 C1 HTTP answers and retirement."""
import argparse
import hashlib
import json
from pathlib import Path

import c1_task_score as score
from c1_attention import release
from c1_inverse import PLAN as TIMING
from c1_long_quad import PLAN as TRACE, SOURCE, SWITCH
from report import check, read, sha

PLAN = '5003000ee57f3e948618c37cb25b77d469ace745ac97497510ee3ef9a40081cf'
TASKS = ('exact_recall', 'structured_math', 'typed_tool')


def normalized(choice):
    """Preserve raw visible arguments and content. Ignore only server-assigned call IDs."""
    msg = choice['message']
    functions = [dict(kind=call['type'], function=call['function']) for call in msg.get('tool_calls') or []]
    return dict(content=msg.get('content'), calls=functions, finish=choice['finish_reason'])


def check_prefill(tokens, clock, expected, full_chunks):
    """Every retained fixture ends in a partial block after the specified full chunks."""
    whole, remainder = divmod(expected, 2048)
    check(whole == full_chunks and remainder and clock['prefill_calls'] == whole + 1 and
          clock['cached_tokens'] == clock['ssd_cached_tokens'] == 0 and
          clock['prefill_tokens'] == tokens['prompt_tokens'] == expected, 'unqualified prefill')


def answers(records, checked, plan, mode, *, full_chunks=1):
    check(set(records) == set(checked) == set(TASKS), 'task coverage')
    result = {}
    for task in TASKS:
        rec, verdict = records[task], checked[task]
        digest = hashlib.sha256(json.dumps(rec['input'], sort_keys=True).encode()).hexdigest()
        check(digest == plan['reference_inputs'][task], 'input drift')
        if rec['status'] != 200:
            check(not verdict['ok'] and verdict['status'] == rec['status'], 'missed HTTP error')
            result[task] = dict(ok=False, status=rec['status'])
            continue
        response = rec['output']
        choice, = response['choices']
        tokens, clock = response['usage'], response['lie_timings']
        check(clock['valid'] and clock['decode_mode'] == mode, 'invalid HTTP mode or clock')
        check_prefill(tokens, clock, plan['reference_tokens'][task], full_chunks)
        check(0 <= clock['mtp_accepted_tokens'] <= clock['mtp_drafted_tokens'] and
              (clock['mtp_drafted_tokens'] > 0) == (mode == 'mtp'), 'decode activation')
        ok = score.grade(task, choice['message'], choice['finish_reason'])
        check(verdict['ok'] == ok and verdict['usage'] == tokens and
              verdict['answer'] == choice['message'] and verdict['finish'] == choice['finish_reason'],
              'review discrepancy')
        result[task] = dict(ok=ok, status=200, answer=normalized(choice),
                            completion=tokens['completion_tokens'], drafted=clock['mtp_drafted_tokens'],
                            accepted=clock['mtp_accepted_tokens'], calls=clock['decode_calls'])
    return result


def compare(control, candidate):
    check(set(control) == set(candidate) == set(TASKS), 'missing task')
    ok = [sum(x['ok'] for x in group.values()) for group in (control, candidate)]
    exact, counts = [], []
    for key in TASKS:
        a, b = control[key], candidate[key]
        if a['status'] != 200 or b['status'] != 200:
            continue
        if a['answer'] == b['answer']:
            exact.append(key)
        if all(a[k] == b[k] for k in ('completion', 'drafted', 'accepted', 'calls')):
            counts.append(key)
    lost = [k for k in TASKS if control[k]['ok'] and not candidate[k]['ok']]
    return dict(passes=ok, identical_visible=exact, identical_counts=counts, regressions=lost,
                control=control, quad=candidate)


def preparation(lines):
    """Keep preparation distinct from actual launches and absence from a measured zero."""
    result = {}
    for marker in ('LIE_HC_UP_PANEL_MODEL', 'LIE_HC_DOWN_TILE12', 'LIE_HC_UP_TILE12'):
        values = [json.loads(row[len(marker)+1:]) for row in lines if row.startswith(marker+' ')]
        check(len(values) == 1, 'ambiguous preparation '+marker)
        item, = values
        result[marker] = {k: item[k] for k in ('state','consumer','reason','profile','mirror_bytes')
                          if k in item}
    sizes = [int(line.split()[1].split('=')[1]) for line in lines
             if line.startswith('LIE_Q8_SESSION_GREEDY pack_bytes=')]
    check(len(sizes) <= 1, 'ambiguous session packing')
    return dict(packs=result, greedy_bytes_reported=sizes[0] if sizes else None)


def report(evidence):
    def scope(name):
        return evidence/('g01-unified-'+name+'-20261213-r1')

    run, prev = scope('quad-quality'), scope('quad-inverse')
    remote = run/'remote'
    plan, review, record = release(run, PLAN, read(prev/'post-release.json'))
    witness = scope('long-quad-first2k')/'plan.json'
    build = scope('long-quad-build')/'proof.json'
    check(sha(witness) == plan['bench_plan'] == TRACE and sha(build) == plan['build_proof_sha256']
          and sha(prev/'plan.json') == plan['parent_plan'] == TIMING
          and sha(remote/'review.stdout') == sha(run/'offline-review.json')
          and sha(Path(score.__file__)) == plan['grader_sha256'], 'input provenance')
    return replay(remote, plan, review, record, read(witness), read(build), SOURCE)


def replay(remote, plan, review, record, bench, proof, source, *, baseline=None, automatic_check=None):
    """Replay two attention arms and, when provided, a paired unpacked Q2 baseline."""
    labels = ('q4-ar', 'q4-mtp', 'q2-ar', 'q2-mtp') if baseline is None else ('q2-ar', 'q2-mtp')
    arms = ('control', 'quad') if baseline is None else ('control', 'quad', 'base')

    def check_environment(step, label, arm):
        if automatic_check:
            automatic_check(step, bench, baseline, label, arm)
            return
        reference, selector = (baseline, 'control') if arm == 'base' else (bench, arm)
        same, = [w for w in reference['work'] if w['name'] == f'timing-{label}-{selector}-a']
        env = same['env'].copy()
        check(env.pop('LIE_BENCH_FORCE_SNAPSHOT') == '1' and env == step['env']
              and env.get(SWITCH) == ('1' if arm == 'quad' else None), 'selector drift')

    return replay_cases(remote, plan, review, record, bench, proof, source, labels, arms,
                        check_environment, bench_key='joint' if automatic_check else 'bench')


def replay_cases(remote, plan, review, record, bench, proof, source, labels, arms, check_environment,
                 *, bench_key='bench', native=False, full_chunks=1):
    """Validate HTTP controls at native 4096 or the release allocation."""
    server = proof['binaries']['server']
    check(server['identity']['build_id'] == plan['source'] == source and
          plan['assets']['server']['sha256'] == server['sha256'] and
          proof['binaries']['bench']['sha256'] == bench['assets'][bench_key]['sha256'] and
          server['hip'] == plan['server_hip'] == proof['binaries']['bench']['hip'] and
          plan['model_assets'] == bench['model_assets'], 'server build or weights')
    closed = read(remote/'strong-closure.json')
    check(set(closed['artifact_hashes']) == {p.name for p in remote.iterdir()} -
          {'strong-closure.json', 'release.json'}, 'inventory drift')
    check(len(closed['scans']) == 2 and all(not (s['listening_ports'] or s['owned_pids'] or
          s['kfd'] or any(s['groups'].values())) for s in closed['scans']), 'incomplete retirement')
    steps = {w['name']: w for w in plan['work']}
    check(len(steps) == len(plan['work']) == 1 + len(arms)*len(labels)
          and 'preflight-server' in steps, 'phase count')
    result = {}
    for label in labels:
        quant, mode = label.split('-')
        parts = []
        observed = []
        available = {}
        for arm in arms:
            name = 'quality-'+label+'-'+arm
            step = steps[name]
            check_environment(step, label, arm)
            command = read(remote/(name+'-command.json'))
            actual = {k:v for k,v in command['env'].items() if k.startswith('LIE_')}
            check(actual == step['env'], 'unexpected runtime override')
            argv = read(remote/(name+'.argv.json'))
            bindings = {'--host':'127.0.0.1', '--management-host':'127.0.0.1',
                        '--port':str(plan['ports'][0]), '--management-port':str(plan['ports'][1]),
                        '--context':'4096' if native else '262273', '--prefill-chunk':'2048',
                        '--model':plan['model_assets']['qwen_'+quant]['path'],
                        '--thinking':'off', '--scheduler':'cold-exclusive', '--max-active':'1',
                        '--kv-live-session-cache':'off', '--kv-cache-ram-mb':'0', '--max-output-tokens':'96'}
            if native:
                check('--rope-scaling' not in argv, 'unexpected RoPE override')
            else:
                bindings['--rope-scaling'] = 'yarn2'
            check(argv[0] == plan['assets']['server']['path'] and
                  all(argv.count(k) == 1 and argv[argv.index(k)+1] == v for k,v in bindings.items())
                  and argv.count('--mtp') == int(mode == 'mtp'), 'server configuration')
            ident = read(remote/(name+'.server-identity.json'))
            ready = read(remote/(name+'.ready.json'))
            check(ident in closed['owned_identities'] and
                  read(remote/(name+'.server-exit.json'))['exit'] == 0 and
                  ready['ready'] and ready['scheduler']['policy'] == 'cold-exclusive', 'server lifetime')
            parts.append(answers(read(remote/(name+'.result.json')), review['cases'][name], plan, mode,
                                 full_chunks=full_chunks))
            observed.append(preparation((remote/(name+'.server.log')).read_text().splitlines()))
            available[arm] = closed['phases'][name]['lowest_available_memory_bytes']
        check(all(value == observed[0] for value in observed), 'preparation changed within mode')
        pairs = [(label, 0, 1)]
        if 'base' in arms:
            pairs += [(label+'-panel', 2, 0), (label+'-joint', 2, 1)]
        for key, a, b in pairs:
            cell = result[key] = compare(parts[a], parts[b])
            if 'base' in arms or native or 'quad' not in arms:
                cell['arms'] = [arms[a], arms[b]]
                cell['candidate'] = cell.pop('quad')
            cell.update(preparation=observed[0], min_host_available_bytes=available)
            check(sorted(cell['regressions']) == sorted(review['regressions'][key]), 'regression')
    passed = all(cell['passes'] == [3,3] for cell in result.values())
    check(passed == review['all_tasks_passed'], 'task verdict')
    # The server child writes its exit code separately. The supervisor owns
    # thermal samples for each entire process group, including review.
    check(set(closed['phases']) == set(steps) | {'review'}, 'missing thermal phase')
    for name, phase in closed['phases'].items():
        check(phase == read(remote/(name+'-exit.json')), 'inconsistent phase status')
    peak = max(phase['peak_cpu_mc'] for phase in closed['phases'].values())
    check(peak <= plan['cpu_limit_mc'] == 100000, 'temperature')
    return dict(cases=result, window=record, peak_cpu_mc=peak, passed=passed, binary=server['sha256'],
                build=source, hip=server['hip'], inputs=plan['reference_inputs'],
                physical=plan['reference_tokens'], fixture_plan=plan['fixture_plan'])


def table(data):
    for label, item in data['cases'].items():
        a, b = item['passes']
        fields = ['HTTP 262273 '+label.upper(), str(a)+'/3', str(b)+'/3',
                  str(len(item['identical_visible']))+'/3', str(len(item['identical_counts']))+'/3',
                  ', '.join(item['regressions']) or 'none']
        yield '| ' + ' | '.join(fields) + ' |'


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('evidence', type=Path)
    arg.add_argument('--check-table', type=Path)
    arg.add_argument('--table', action='store_true')
    args = arg.parse_args()
    data = report(args.evidence)
    lines = list(table(data))
    if args.check_table:
        doc = args.check_table.read_text().splitlines()
        for row in lines:
            check(doc.count(row) == 1, 'stale or duplicate row '+row)
    print('\n'.join(lines) if args.table else json.dumps(data, sort_keys=True, indent=2))
