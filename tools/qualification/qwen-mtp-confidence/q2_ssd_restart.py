# SPDX-License-Identifier: MIT
"""Review original Q2 MTP checkpoint isolation across six C1 process starts."""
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


def trial(rows, prompt, hot):
    real = rows[0]['synthetic'] is False
    events = ['identity', 'core_ready', 'input', 'job', 'sample']
    if real:
        events.append('kernel_dispatch')
    require([row['event'] for row in rows] == events + ['ssd_drained', 'complete']
            and rows[-1]['exit_code'] == 0, 'incomplete C1 trial')
    identity, ready, physical, job, sample = rows[:5]
    drained = rows[-2]
    observed = dispatches(ready['kernel_plan'], rows[5]['kernel_plan'], hot) if real else None
    expected = dict(suite='core', execution='shared-reactive-core', mode='mtp',
                    input_kind='physical-tokens', users=1, output_limit=128,
                    context_capacity=4096, prefill_capacity=4096, prefill_chunk=2048,
                    warmups=0, repetitions=1, eos_policy='ignore', rope_scaling='native',
                    reasoning_mode='on', cache_policy='ssd', checkpoint_policy='ds4',
                    cache_capture_finish=False, live_session_cache=False,
                    prefix_cache_bytes=0, ssd_quota_bytes=3 << 30, ssd_staging_bytes=1 << 30)
    require(all(identity[k] == v for k, v in expected.items()) and
            identity['generation']['temperature'] == 0, 'changed protocol')
    require(physical['physical_ids'] == prompt and
            physical['physical_ids_sha256'] == digest(prompt) and
            physical['prompt_tokens'] == job['prompt_tokens'] == len(prompt) == 2048,
            'changed prompt')
    require(job['finish'] == 'length' and len(job['output_ids']) == job['output_tokens'] ==
            sample['output_tokens'] == 128 and job['decode_calls'] + job['mtp_accepted_tokens'] == 128
            and job['mtp_drafted_tokens'] > 0 and
            0 <= job['mtp_accepted_tokens'] <= job['mtp_drafted_tokens'], 'generation')
    require(job['live_cached_tokens'] == job['checkpoint_replayed_tokens'] ==
            job['checkpoint_replay_calls'] == 0, 'live hit or replay')
    require(job['prefill_tokens'] == (0 if hot else 2048) and
            job['prefill_calls'] == int(not hot) and
            job['cached_tokens'] == job['ssd_cached_tokens'] == (2048 if hot else 0) and
            sample['ssd_hits'] == int(hot) and sample['ssd_misses'] == int(not hot) and
            drained['writes'] == int(not hot), 'unexpected SSD reuse')
    require(job['cache_restore_ns'] > 0 and job['ssd_read_ns'] > 0 if hot else
            job['cache_restore_ns'] == 0 and drained['write_ns'] > 0, 'transfer missing')
    require(drained['pending'] == 0 and drained['entries'] > 0 and
            0 < drained['disk_bytes'] <= identity['ssd_quota_bytes'] and
            all(drained[k] == sample['ssd_'+k] == 0 for k in ('errors', 'evictions', 'skipped')),
            'store drain')
    return dict(host_dispatch=observed, prefill_calls=job['prefill_calls'], computed=job['prefill_tokens'],
                restored=job['ssd_cached_tokens'], writes=drained['writes'],
                entries=drained['entries'], disk_bytes=drained['disk_bytes'],
                read_ns=job['ssd_read_ns'], restore_ns=job['cache_restore_ns'],
                output_sha256=digest(job['output_ids']), drafted=job['mtp_drafted_tokens'],
                accepted=job['mtp_accepted_tokens'])


def review(root, pin):
    for name, sha in [('plan.json', pin), ('tokens.json', read(root/'plan.json')['tokens_sha256'])]:
        require(hashlib.sha256((root/name).read_bytes()).hexdigest() == sha, name)
    plan, prompt = read(root/'plan.json'), read(root/'tokens.json')
    asset = plan['assets']['bench']
    model = plan['model_assets']['qwen_q2']['path']
    require(plan['qualification']['physical_sha256'] == digest(prompt), 'token digest')
    names = [f'q2-ssd-{arm}-{phase}' for arm in 'abc' for phase in ('cold', 'hot')]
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
        result = trial(rows, prompt, hot)
        store = read(root/(name+'-store.json'))
        require(sum(size for size in store.values()) == result['disk_bytes'] and
                sum(size > 0 for size in store.values()) == result['entries'], name+' disk inventory')
        if hot:
            cold = name.removesuffix('hot')+'cold'
            require(store == read(root/(cold+'-store.json')) and
                    all(result[k] == trials[cold][k] for k in ('output_sha256', 'drafted', 'accepted')),
                    name+' restart drift')
        trials[name] = result
    return dict(plan_sha256=pin, passed=True, trials=trials,
                distinct_outputs=len({t['output_sha256'] for t in trials.values()}))


if __name__ == '__main__':
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, indent=2))
