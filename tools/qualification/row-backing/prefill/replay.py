#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconstruct the Q4 C1 storage comparison from sealed, local receipts."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def require(test, label):
    if not test:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def digest(values):
    raw = json.dumps(values, separators=(',', ':'), sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def check_receipts(run, build, reference, source, *, poststage='poststage.json'):
    """Verify ownership, inventory and workload. Review outcome is checked separately."""
    remote = run / 'remote'
    plan = read(remote / 'plan.json')
    strong = read(remote / 'strong-closure.json')
    release = read(remote / 'release.json')
    post = read(run / 'post-release.json')
    identity = sha(remote / 'plan.json')
    require(identity == sha(run / 'plan.json') == (run / 'plan.sha256').read_text().strip()
            == release['plan_sha256'] == strong['plan_sha256'], 'plan')
    require(strong['retirement_passed'] and strong['registry_owned']
            and strong['model_metadata_unchanged'] and not release['future_grant'], 'closure')
    require(sha(remote / 'strong-closure.json') == release['strong_closure_sha256']
            == post['strong_sha256'] and post['passed']
            and sha(remote / 'release.json') == post['release_sha256'], 'release')
    require(len(strong['scans']) == 2 and post['scans'] == [{'owned': [], 'kfd': []}]*2, 'scans')
    for s in strong['scans']:
        require(not s['owned_pids'] and not s['kfd'] and not any(s['groups'].values()), 'occupied')
    hashes = strong['artifact_hashes']
    require(set(hashes) == {f.name for f in remote.iterdir()} - {'strong-closure.json', 'release.json'},
            'inventory')
    for name, value in hashes.items():
        require(Path(name).name == name and sha(remote / name) == value, name)
    require(plan['reference_plan_sha256'] == sha(reference / 'plan.json')
            and plan['tokens_sha256'] == hashes['tokens.json'] == sha(reference / 'tokens.json'),
            'retained corpus')
    require(plan['trial_build_sha256'] == sha(build / 'proof.json'), 'build proof')
    proof = read(build / 'proof.json')
    require(proof['bench'] == hashes['bench'] == plan['assets']['bench']['sha256']
            and proof['identity'] == read(remote / 'preflight-bench.stdout'), 'masked identity')
    for key, value in proof['inputs'].items():
        path = (source / key).resolve()
        require(path.is_relative_to(Path(__file__).resolve().parents[2]) and
                sha(path) == value, key)
    before = read(run / 'prestage.json')
    after = read(run / poststage)
    require(sha(run / 'prestage.json') == plan['prestage_sha256'] and
            before['plan'] == after['plan'], 'page sample')
    pages = []
    overlap = []
    for sample in (before, after):
        require(sample['stable_file_identities'] and sample['read_bytes_delta'] == 0
                and sample['receipt'] == plan['alternate']['receipt_sha256'], 'alternate')
        require([v['which'] for v in sample['samples']] == ['original','plain','plain','original'],
                'sampling order')
        masks = [v['bits'] for v in sample['samples']]
        require(all(len(s) == sample['pages'] and set(s) <= {'0','1'} for s in masks),
                'sample geometry')
        pages.append([s.count('1') for s in masks])
        overlap.append(sum(a == b == '1' for a,b in zip(*masks[:2],strict=True)))
    require(plan['cpu_limit_mc'] == 100000, 'thermal limit')
    for phase in plan['work']:
        name = phase['name']
        receipt = read(remote / (name + '-exit.json'))
        require(receipt['actual_exit_code'] == 0 and receipt['error'] is None
                and receipt['peak_cpu_mc'] <= plan['cpu_limit_mc'], name)
    return plan, dict(plan=identity, strong=post['strong_sha256'], release=post['release_sha256'],
                      released_at=release['at'], artifacts=len(hashes), source=plan['source'],
                      binary=proof['bench'], hip_image=proof['image'], build=proof['identity']['build_id'],
                      tokens=hashes['tokens.json'], reference=plan['reference_plan_sha256'],
                      pages=before['pages'], resident_counts_before_after=pages,
                      sampled_both_before_after=overlap)


def check_window(run, build, reference, *, source=Path(__file__).resolve().parent,
                 poststage='poststage.json'):
    plan, result = check_receipts(run, build, reference, source, poststage=poststage)
    remote = run / 'remote'
    strong = read(remote / 'strong-closure.json')
    receipt = read(remote / 'review-exit.json')
    require(len(plan['work']) == 9 and not strong['failure'], 'scope or review')
    require(receipt['actual_exit_code'] == 0 and receipt['error'] is None
            and receipt['peak_cpu_mc'] <= plan['cpu_limit_mc'], 'review')
    require(sha(run / 'offline-review.json') == strong['artifact_hashes']['matched-comparison.json'],
            'review replay')
    return plan, result


def measure(paths, spec, mode, tokens, expected, plan, *, reader=None):
    remote, reference = paths
    name = spec['name']
    trial = '-new-' in name if reader is None else reader in ('trial', 'demand')
    actual = read(remote / (name + '-command.json'))
    prior = read(reference / f'q4-{mode}-new-a-command.json')
    env = actual['env'].copy()
    if reader == 'demand':
        require(env.pop('G01_DEMAND_MISS', None) == '1', 'demand selector')
    if reader == 'auto':
        require(env.pop('XDG_CACHE_HOME') == str(Path(plan['alternate']['entry']).parents[2]),
                'default backing root')
    if trial:
        require(env.pop('G01_PP_REUSE_DIRECTORY') == str(Path(plan['alternate']['entry']).parent),
                'backing directory')
    require(env == prior['env'] and spec['argv'] == actual['argv'], 'unexpected settings')
    args = actual['argv'].copy()
    require(args[0] == plan['assets']['bench']['path'], 'program')
    for flag, leaf in (('--output', name+'.jsonl'), ('--tokens-file', 'tokens.json')):
        pos = args.index(flag) + 1
        require(Path(args[pos]) == Path(args[0]).with_name(leaf), flag)
        args[pos] = prior['argv'][pos]
    require(args[1:] == prior['argv'][1:], 'changed workload')
    rows = list(map(json.loads, (remote / (name + '.jsonl')).read_text().splitlines()))
    require([r['event'] for r in rows] == ['identity','core_ready'] +
            ['input','job','sample','walk_point']*4 + ['kernel_dispatch','complete'], name)
    require(rows[0]['build_id'] == plan['assets']['bench']['identity']['build_id']
            and rows[0]['mode'] == mode and rows[0]['context_capacity'] == 262273
            and rows[0]['cache_policy'] == 'off' and rows[-1]['exit_code'] == 0, 'identity')
    dispatch = rows[-2]['kernel_plan']
    require(dispatch['host_dispatch_observed'], 'host dispatch')
    lines = (remote / (name + '.stderr')).read_text().splitlines()
    storage = [json.loads(v.split(' ',1)[1]) for v in lines if v.startswith('G01_PP_STORAGE ')]
    require(len(storage) == int(trial), 'per-reader counters')
    receipt = read(remote / (name + '-exit.json'))
    vm = {k: receipt['vm_after']['counters'][k] - v
          for k,v in receipt['vm_before']['counters'].items()}
    require(all(v >= 0 for v in vm.values()), 'reset VM counter')
    points = []
    for i in range(4):
        inp, job, _, walk = rows[2+i*4:6+i*4]
        require(inp['physical_ids'] == tokens[:2048*(i+1)] and
                job['prompt_tokens'] == 2048*(i+1) and job['cached_tokens'] == 2048*i and
                job['prefill_tokens'] == 2048 and job['prefill_calls'] == 1 and
                walk['restore_method'] == ('snapshot' if i else 'none') and not walk['replayed_tokens']
                and job['finish'] == 'length' and len(job['output_ids']) == job['output_tokens'] == 128,
                f'{name} point {i}')
        for k, count in (('prefill',2048), ('decode',128)):
            ns = job['checkpoint_'+k+'_ns']
            require(ns == walk[k+'_ns'] and ns > 0 and abs(count*1e9/ns - walk[k+'_tps']) < 1e-6,
                    f'{name} {k} timer')
        points.append(dict(pp_ns=walk['prefill_ns'], tg_ns=walk['decode_ns'],
                           drafted=job['mtp_drafted_tokens'], accepted=job['mtp_accepted_tokens'],
                           calls=job['decode_calls'], outputs=digest(job['output_ids']),
                           changed=sum(a!=b for a,b in zip(job['output_ids'],expected[i],strict=True))))
    return dict(name=name, storage=storage[0] if trial else None, host_vm_delta=vm,
                load_ns=rows[1]['load_to_ready_ns'], host_plan=digest(dispatch),
                cpu_mc=receipt['peak_cpu_mc'], seconds=receipt['seconds'],
                available_min=receipt['lowest_available_memory_bytes'], points=points)


def compare(runs, mode):
    a, b = [runs[tag] for tag in ('ref-a','ref-b')], [runs[tag] for tag in ('new-a','new-b')]
    comparisons = []
    for i in range(4):
        row = dict(frontier=(i+1)*2048, mode=mode)
        for key, count in (('pp', 2048), ('tg',128)):
            ra, rb = [[count*1e9/run['points'][i][key+'_ns'] for run in group] for group in (a,b)]
            row[key] = dict(control=median(ra), trial=median(rb),
                            change=100*(median(rb)/median(ra)-1),
                            pairs=[100*(y/x-1) for x,y in zip(ra,rb,strict=True)])
        row['same_outputs'] = len({r['points'][i]['outputs'] for r in a+b}) == 1
        row['same_drafts'] = len({(p['drafted'],p['accepted']) for p in
                                  (r['points'][i] for r in a+b)}) == 1
        comparisons.append(row)
    return dict(order=list(runs), runs=list(runs.values()), comparisons=comparisons,
                same_host_plan=len({r['host_plan'] for r in a+b}) == 1,
                changed_ids=sum(p['changed'] for r in a+b for p in r['points']),
                reached=all(32768 <= sum(r['storage'][:2]) <= 131072 and
                            min(r['storage'][1:])>0 for r in b),
                timing_screen=all(min(p['pp']['pairs'])>=0 and min(p['tg']['pairs'])>=-2
                                  for p in comparisons))


def check_order(plan, previous):
    swapped = 'reverse_of' in plan
    require(swapped == (previous is not None), 'supply --previous only for the second window')
    if swapped:
        parent = read(previous / 'plan.json')
        require(sha(previous / 'plan.json') == plan['reverse_of'] and
                sha(previous / 'remote/release.json') == plan['predecessor_release_sha256']
                and sha(previous / 'remote/strong-closure.json') == plan['predecessor_strong_sha256'],
                'previous window')
        for key in ('model_assets','tokens_sha256','screen','review_sha256','trial_build_sha256',
                    'alternate','expected_output_sha256','time_limit_s','cpu_limit_mc'):
            require(parent[key] == plan[key], key)
        prior = json.loads(json.dumps(parent['work']).replace(parent['label'], plan['label']))
        require(plan['work'] == [prior[i] for i in [0,7,8,5,6,3,4,1,2]], 'swapped commands')
    modes = [('mtp','ABBA'),('ar','BAAB')] if swapped else [('ar','ABBA'),('mtp','BAAB')]
    suffixes = 'bbaa' if swapped else 'aabb'
    names = [f"q4-{mode}-{'ref' if arm=='A' else 'new'}-{suffix}"
             for mode, pattern in modes for arm, suffix in zip(pattern, suffixes, strict=True)]
    require([w['name'] for w in plan['work']] == ['preflight-bench']+names, 'order')
    return [mode for mode, _ in modes]


def replay(run, build, reference, previous=None, *, source=Path(__file__).resolve().parent,
           measure_run=measure, compare_runs=compare, poststage='poststage.json'):
    plan, result = check_window(run, build, reference, source=source, poststage=poststage)
    remote = run / 'remote'
    tokens = read(remote / 'tokens.json')
    ref = reference / 'remote'
    require(len(tokens) == 8192, 'token count')
    report = read(remote / 'matched-comparison.json')
    result['cases'] = {}
    for mode in check_order(plan, previous):
        name = f'q4-{mode}'
        retained = ref / (name+'-new-a.jsonl')
        require(sha(retained) == read(ref / 'strong-closure.json')['artifact_hashes'][retained.name],
                'reference stream')
        expected = [v['output_ids'] for v in map(json.loads, retained.read_text().splitlines())
                    if v['event'] == 'job']
        require(digest(expected) == plan['expected_output_sha256'][mode], 'output anchor')
        runs = {spec['name'][len(name)+1:]: measure_run((remote,ref), spec, mode, tokens, expected, plan)
                for spec in plan['work'] if spec['name'].startswith(name+'-')}
        case = compare_runs(runs,mode)
        prior = report['cases'][name]
        require(prior['reached'] == case['reached'] and prior['timing_screen'] == case['timing_screen']
                and prior['archived_match'] == (case['changed_ids'] == 0), 'review mismatch')
        for actual, other in zip(case['comparisons'], prior['comparisons'], strict=True):
            for k in ('pp','tg'):
                require(actual[k]['pairs'] == other[k]['opposite_pairs_pct'], 'pair mismatch')
            require(actual['same_outputs'] == (not any(other['output_differences']))
                    and actual['same_drafts'] == other['draft_accept_equivalent'], 'output mismatch')
        result['cases'][mode] = case
    return result


def table(report):
    for mode, case in report['cases'].items():
        for point in case['comparisons']:
            fields = [mode.upper(), str(point['frontier'])]
            for k in ('pp','tg'):
                r = point[k]
                fields += [f"{r['control']:.2f} → {r['trial']:.2f}",
                           ' / '.join(f'{v:+.2f}%' for v in r['pairs'])]
            yield '| ' + ' | '.join(fields) + ' |'


def pooled_table(first, second):
    """Pool individual invocations, retaining the registered per-window decision."""
    for mode in ('ar','mtp'):
        cases = [report['cases'][mode] for report in (first,second)]
        runs = [r for case in cases for r in case['runs']]
        arms = [[r for r in runs if r['storage'] is None],
                [r for r in runs if r['storage'] is not None]]
        require(all(len(a)==4 for a in arms), 'pooled arms')
        for i in range(4):
            fields = [mode.upper(), str(2048*(i+1))]
            for key, count in (('pp',2048),('tg',128)):
                rates = [[count*1e9/run['points'][i][key+'_ns'] for run in group] for group in arms]
                fields += [f"{median(s):.2f} ({min(s):.2f}–{max(s):.2f})" for s in rates]
            yield '| ' + ' | '.join(fields) + ' |'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run','build','reference'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--check-table', type=Path)
    parser.add_argument('--table', action='store_true')
    parser.add_argument('--pooled', action='store_true', help='include the first window in the table')
    args = parser.parse_args()
    data = replay(args.run, args.build, args.reference, args.previous)
    lines = list(table(data))
    if args.pooled:
        require(args.previous is not None, 'pooling requires two verified windows')
        original = replay(args.previous, args.build, args.reference)
        lines += list(pooled_table(original, data))
    if args.check_table:
        doc = args.check_table.read_text().splitlines()
        for row in lines:
            require(doc.count(row) == 1, 'stale or duplicate row '+row)
    print('\n'.join(lines) if args.table else json.dumps(data, sort_keys=True, indent=2))
