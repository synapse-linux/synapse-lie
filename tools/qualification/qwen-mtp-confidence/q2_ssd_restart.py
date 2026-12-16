# SPDX-License-Identifier: MIT
"""Review original Q2 MTP checkpoint isolation across C1 and C8 process restarts."""
import hashlib
import json
from pathlib import Path
import struct
import sys


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def digest(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()


def dispatches(ready, final, hot):
    """Only these CPU-side counters are observable without a device trace."""
    require(ready['supported'] and final['supported'] and final['host_dispatch_observed']
            and ready['fingerprint'] == final['fingerprint']
            and ready['provider'] == final['provider'] == 'qwen-dense'
            and ready['abi'] == final['abi'], 'changed kernel plan')
    counts = dict(prefill=0, decode=0)
    for selected, observed in zip(ready['entries'], final['entries'], strict=True):
        n = observed['dispatch_count']
        mask = int(observed['observed_route_mask'], 16)
        require(type(n) is int and n >= 0 and bool(n) == bool(mask)
                and observed['phase'] in counts and selected['dispatch_count'] == 0
                and int(selected['observed_route_mask'], 16) == 0 and
                dict(observed, dispatch_count=0, observed_route_mask=selected['observed_route_mask'])
                == selected, 'inconsistent dispatch')
        counts[observed['phase']] += n
    require(counts['decode'] > 0 and (counts['prefill'] == 0) == hot,
            'dispatch disagrees with restore')
    return counts


def check_row(physical, job, prompt, hot):
    require(physical['physical_ids'] == prompt and
            physical['physical_ids_sha256'] == digest(prompt) and
            physical['prompt_tokens'] == job['prompt_tokens'] == len(prompt) == 2048,
            'changed prompt')
    require(job['finish'] == 'length' and len(job['output_ids']) == job['output_tokens'] ==
            128 and job['decode_calls'] + job['mtp_accepted_tokens'] == 128
            and job['mtp_drafted_tokens'] > 0 and
            0 <= job['mtp_accepted_tokens'] <= job['mtp_drafted_tokens'], 'generation')
    require(job['live_cached_tokens'] == job['checkpoint_replayed_tokens'] ==
            job['checkpoint_replay_calls'] == 0, 'live hit or replay')
    require(job['prefill_tokens'] == (0 if hot else 2048) and
            job['prefill_calls'] == int(not hot) and
            job['cached_tokens'] == job['ssd_cached_tokens'] == (2048 if hot else 0),
            'unexpected user reuse')
    require(job['cache_restore_ns'] > 0 and job['ssd_read_ns'] > 0 if hot else
            job['cache_restore_ns'] == 0, 'transfer missing')
    return dict(prefill_calls=job['prefill_calls'], computed=job['prefill_tokens'],
                restored=job['ssd_cached_tokens'], read_ns=job['ssd_read_ns'],
                restore_ns=job['cache_restore_ns'], output_sha256=digest(job['output_ids']),
                drafted=job['mtp_drafted_tokens'], accepted=job['mtp_accepted_tokens'])


def trial(rows, prompt, hot, users=1, context=4096):
    real = rows[0]['synthetic'] is False
    events = ['identity', 'core_ready'] + ['input', 'job'] * users + ['sample']
    if real:
        events.append('kernel_dispatch')
    require([row['event'] for row in rows] == events + ['ssd_drained', 'complete']
            and rows[-1]['exit_code'] == 0, f'incomplete C{users} trial')
    identity, ready = rows[:2]
    sample, drained = rows[2+2*users], rows[-2]
    observed = dispatches(ready['kernel_plan'], rows[-3]['kernel_plan'], hot) if real else None
    expected = dict(suite='core', execution='shared-reactive-core', mode='mtp',
                    input_kind='physical-tokens', users=users, output_limit=128,
                    context_capacity=context, prefill_capacity=4096, prefill_chunk=2048,
                    warmups=0, repetitions=1, eos_policy='ignore', rope_scaling='native',
                    reasoning_mode='on', cache_policy='ssd', checkpoint_policy='ds4',
                    cache_capture_finish=False, live_session_cache=False,
                    prefix_cache_bytes=0, ssd_quota_bytes=3 << 30, ssd_staging_bytes=1 << 30)
    if users == 8:
        expected.update(input_kind='physical-token-cohort', cohort_kind='physical-token-cohort',
                        cohort_prompt_tokens=2048, cohort_stride_tokens=2048)
    require(all(identity[k] == v for k, v in expected.items()) and
            identity['generation']['temperature'] == 0, 'changed protocol')
    require(users in (1, 8) and len(prompt) == users*2048, 'input size')
    entries = []
    for user in range(users):
        physical, job = rows[2+user*2:4+user*2]
        if users == 8:
            require(physical['user'] == job['user'] == user, 'user order')
        entries.append(check_row(physical, job, prompt[user*2048:(user+1)*2048], hot))
    require(len({row['physical_ids_sha256'] for row in rows if row['event'] == 'input'})
            == users, 'duplicate input')
    require(sample['output_tokens'] == users*128 and sample['ssd_hits'] == users*int(hot)
            and sample['ssd_misses'] == users*int(not hot) and
            drained['writes'] == users*int(not hot), 'unexpected SSD reuse')
    require(hot or drained['write_ns'] > 0, 'store timing')
    require(drained['pending'] == 0 and drained['entries'] >= users and
            0 < drained['disk_bytes'] <= identity['ssd_quota_bytes'] and
            all(drained[k] == sample['ssd_'+k] == 0 for k in ('errors', 'evictions', 'skipped')),
            'store drain')
    result = dict(host_dispatch=observed, writes=drained['writes'],
                  entries=drained['entries'], disk_bytes=drained['disk_bytes'])
    if users == 1:
        return dict(result, **entries[0])
    calls = sample['decode_batches'] + sample['decode_single_calls']
    decoded = sample['decode_batch_rows'] + sample['decode_single_calls']
    service = sample['decode_service']
    require(sample['users'] == 8 and 0 < calls == service['calls'] <= decoded and
            service['tokens'] == decoded + sum(row['accepted'] for row in entries) == 1024
            and 2*sample['decode_batches'] <= sample['decode_batch_rows'] <=
            8*sample['decode_batches'], 'decode work')
    return dict(result, users=entries, decode_batches=sample['decode_batches'],
                decode_single_calls=sample['decode_single_calls'], decode_rows=decoded,
                decode_ns=service['duration_ns'])


def signature(result):
    return [(row['output_sha256'], row['drafted'], row['accepted'])
            for row in result.get('users', [result])]


def inspect_trials(root, pin):
    """Reconstruct every trial, including those after the first failed comparison."""
    for name, sha in [('plan.json', pin), ('tokens.json', read(root/'plan.json')['tokens_sha256'])]:
        require(hashlib.sha256((root/name).read_bytes()).hexdigest() == sha, name)
    plan, prompt = read(root/'plan.json'), read(root/'tokens.json')
    asset = plan['assets']['bench']
    model = plan['model_assets']['qwen_q2']['path']
    require(plan['qualification']['physical_sha256'] == digest(prompt), 'token digest')
    cohort = plan['schema'] == 'synapse-lie.g01-q2-mtp-ssd-c8.v1'
    users, arms = (8, 'ab') if cohort else (1, 'abc')
    names = [f'q2-ssd-{arm}-{phase}' for arm in arms for phase in ('cold', 'hot')]
    require([p['name'] for p in plan['work']] == ['preflight-bench'] + names, 'scope')
    trials = {}
    for step in plan['work']:
        name = step['name']
        command, status = (read(root/(name+'-'+part+'.json')) for part in ('command', 'exit'))
        require(command['argv'] == step['argv'] and
                command['env'] == dict(PATH='/usr/bin:/bin', LANG='C', LC_ALL='C',
                                       LD_LIBRARY_PATH='/opt/rocm/lib', **step['env']) and
                status['actual_exit_code'] == 0 and status['error'] is None, name+' execution')
        if name == 'preflight-bench':
            require(read(root/(name+'.stdout')) == asset['identity'], 'masked identity')
            continue
        arm = name.split('-')[2]
        hot = name.endswith('-hot')
        if cohort:
            flag = str(int(arm == 'b'))
            require(step['env'] == dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                    LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16=flag, LIE_DIAG_QWEN_Q2_MTP_C8_HC=flag,
                    LIE_DIAG_QWEN_MTP_TARGET_PREFILL='1'), name+' C8 policy')
        else:
            panel, target = str(int(arm == 'a')), str(int(arm != 'c'))
            require(step['env']['LIE_DIAG_QWEN_Q2_MTP_GDN_PANEL16'] == panel and
                    step['env']['LIE_DIAG_QWEN_Q2_MTP_PREFILL_HC'] == panel and
                    step['env']['LIE_DIAG_QWEN_MTP_TARGET_PREFILL'] == target, name+' policy')
        argv = step['argv']
        require(argv[0] == asset['path'] and argv[argv.index('--model')+1] == model and
                argv[argv.index('--kv-disk-dir')+1] == str(Path(asset['path']).parent/'ssd'),
                name+' store or model')
        rows = [json.loads(row) for row in (root/(name+'.jsonl')).read_bytes().splitlines()]
        identity = rows[0]
        build = asset['identity']
        require(identity['synthetic'] is False and identity['mtp_model'] == model and
                identity['provider'] == build['engine'] and
                all(identity[k] == build[k] for k in ('build_id', 'source_pin', 'ownership')),
                name+' provider')
        result = trial(rows, prompt, hot, users)
        store = read(root/(name+'-store.json'))
        require(sum(size for size in store.values()) == result['disk_bytes'] and
                sum(size > 0 for size in store.values()) == result['entries'], name+' disk inventory')
        if hot:
            cold = name.removesuffix('hot')+'cold'
            require(store == read(root/(cold+'-store.json')), name+' store drift')
        trials[name] = result
    return trials


def review(root, pin):
    trials = inspect_trials(root, pin)
    for name, result in trials.items():
        if name.endswith('-hot'):
            cold = name.removesuffix('hot')+'cold'
            require(signature(result) == signature(trials[cold]), name+' restart drift')
    return dict(plan_sha256=pin, passed=True, trials=trials,
                distinct_outputs=len({tuple(row[0] for row in signature(t)) for t in trials.values()}))


if __name__ == '__main__':
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, indent=2))
