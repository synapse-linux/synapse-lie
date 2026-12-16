# SPDX-License-Identifier: MIT
"""Observe Q2 serial and batched proposals without changing the decode controller."""
import hashlib
import json
from pathlib import Path
import sys

from q2_ssd_restart import digest, read, require, signature, trial


PHASES = [('4k-cold', 4096, 'a'), ('4k-hot', 4096, 'a'),
          ('16k-cold', 16384, 'b'), ('16k-hot', 16384, 'b'), ('growth', 16384, 'a')]


def witness(lines, jobs, sample):
    """Match flow indices to users by their full, unique generated streams."""
    groups = []
    end = None
    outputs = {}
    per_flow = {}
    for line in lines:
        if not line.startswith('G01_SSD_'):
            continue
        tag, _, payload = line.partition(' ')
        require(end is None and tag in ('G01_SSD_ROW', 'G01_SSD_END'), 'invalid witness')
        row = json.loads(payload)
        if tag == 'G01_SSD_END':
            end = row
            continue
        (group, index, size, flow, base, limit, width, configured, seeded, serial, vector,
         anchor, drafted, accepted, position, tokens) = row
        require(0 <= flow < 8 and 1 <= size <= 8 and 0 <= index < size, 'invalid group')
        if group == len(groups)+1:
            groups.append([])
        require(group > 0 and group == len(groups) and index == len(groups[-1]) and
                flow not in [r[3] for r in groups[-1]], 'order or repeated flow')
        groups[-1].append(row)
        output = outputs.setdefault(flow, [])
        require(base == 2048+len(output) and position == base+len(tokens)
                and 0 < len(tokens) == 1+accepted <= limit <= 128-len(output)
                and anchor == tokens[0] and 0 <= accepted <= drafted, 'invalid frontier')
        require(all(flag in (0, 1) for flag in (seeded, serial, vector))
                and (not serial or not vector), 'mode')
        if width:
            require(1 <= width <= limit and drafted == width-1, 'draft accounting')
            if vector:
                require(size >= 2 and configured == 1 and width == min(limit, 2), 'vector budget')
            if serial and not seeded:
                require(width == 1, 'unseeded serial proposal')
        else:
            require(limit == 1 and not (drafted or serial or vector), 'missing prepare')
        output.extend(tokens)
        per_flow.setdefault(flow, []).append(row)
    require(end == [len(groups), sum(map(len, groups)), 8] and len(outputs) == len(jobs) == 8,
            'missing witness')
    require(all(all(len(g) == r[2] for r in g) for g in groups), 'incomplete group')
    require(sum(len(g) > 1 for g in groups) == sample['decode_batches'] and
            sum(len(g) for g in groups if len(g) > 1) == sample['decode_batch_rows'] and
            sum(len(g) == 1 for g in groups) == sample['decode_single_calls'], 'call counts')
    by_user = {}
    for flow, tokens in outputs.items():
        matches = [j for j in jobs if j['output_ids'] == tokens]
        require(len(matches) == 1 and matches[0]['user'] not in by_user, 'ambiguous user')
        job, rows = matches[0], per_flow[flow]
        require(len(rows) == job['decode_calls'] and sum(r[12] for r in rows) == job['mtp_drafted_tokens']
                and sum(r[13] for r in rows) == job['mtp_accepted_tokens'], 'per-user totals')
        by_user[job['user']] = rows
    return [by_user[i] for i in range(8)]


def review_rows(root, pin):
    require(hashlib.sha256((root/'plan.json').read_bytes()).hexdigest() == pin, 'plan')
    plan = read(root/'plan.json')
    tokens = read(root/'tokens.json')
    require(hashlib.sha256((root/'tokens.json').read_bytes()).hexdigest() == plan['tokens_sha256']
            and digest(tokens) == plan['qualification']['physical_sha256'], 'corpus')
    steps = plan['work']
    require([s['name'] for s in steps] == ['preflight-bench'] +
            ['q2-'+p[0] for p in PHASES], 'order')
    asset = plan['assets']['bench']
    for step in steps:
        name = step['name']
        command, status = (read(root/(name+'-'+part+'.json')) for part in ('command', 'exit'))
        require(command['argv'] == step['argv'] and
                command['env'] == dict(PATH='/usr/bin:/bin', LANG='C', LC_ALL='C',
                                       LD_LIBRARY_PATH='/opt/rocm/lib', **step['env']) and
                status['actual_exit_code'] == 0 and status['error'] is None, name+' execution')
    require(read(root/'preflight-bench.stdout') == asset['identity'], 'masked identity')
    results, streams, stores = {}, {}, {}
    for step, (key, context, store) in zip(steps[1:], PHASES, strict=True):
        name, argv = step['name'], step['argv']
        require(argv[0] == asset['path'] and argv[argv.index('--kv-disk-dir')+1] ==
                str(Path(asset['path']).parent/('ssd-'+store)) and step['env'] == steps[1]['env'],
                'binary, store or selector')
        rows = list(map(json.loads, (root/(name+'.jsonl')).read_bytes().splitlines()))
        require(rows[0]['synthetic'] is False and rows[0]['mtp_model'] ==
                plan['model_assets']['qwen_q2']['path'] and rows[0]['provider'] == asset['identity']['engine']
                and all(rows[0][k] == asset['identity'][k] for k in ('build_id', 'source_pin', 'ownership')),
                'provider')
        jobs = [r for r in rows if r['event'] == 'job']
        sample = next(r for r in rows if r['event'] == 'sample')
        hot = key.endswith('hot') or (key == 'growth' and sample['ssd_hits'] == 8)
        result = trial(rows, tokens, hot, users=8, context=context)
        files = read(root/(name+'-store.json'))
        require(sum(files.values()) == result['disk_bytes'] and
                sum(size > 0 for size in files.values()) == result['entries'] == 8, 'inventory')
        if hot:
            require(stores[store] == files, 'store changed on hit')
        stores[store] = files
        streams[key] = witness((root/(name+'.stderr')).read_text().splitlines(), jobs, sample)
        results[key] = result
    for key in ('4k-hot', '16k-hot', 'growth'):
        ref = results['4k-cold' if key.startswith('4k') else '16k-cold']
        pair = list(zip(signature(ref), signature(results[key]), strict=True))
        results[key]['output_changes'] = [i for i, (a, b) in enumerate(pair) if a[0] != b[0]]
        results[key]['count_changes'] = [i for i, (a, b) in enumerate(pair) if a[1:] != b[1:]]
        require(not results[key]['output_changes'], 'generated token drift '+key)
    return dict(plan_sha256=pin, witness_verified=True,
                restart_count_parity=not any(v.get('count_changes') for v in results.values()),
                trials=results)


if __name__ == '__main__':
    print(json.dumps(review_rows(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, indent=2))
