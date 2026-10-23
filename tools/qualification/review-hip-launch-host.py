# SPDX-License-Identifier: MIT
"""Review bounded linked-host API clocks, never device execution durations."""
import collections


def host(rows, binding, candidate):
    identity, done = rows[0], rows[-1]
    assert identity['schema'] == 'synapse-lie.hip-host-launch.v1'
    assert identity['event'] == 'identity' and identity['actual_main_exit'] == 0
    assert identity['performance_assessed'] is False and identity['overflow'] == 0
    assert identity['image_base'] > 0 and identity['pid'] > 0
    assert done == dict(event='complete', passed=True, errors=0)
    api = rows[1:-1]
    assert len(api) == identity['records'] and api
    threads = collections.defaultdict(list)
    for i, row in enumerate(api):
        assert row['event'] == 'api' and row['slot'] == i and row['actual_result'] == 0
        assert row['kind'] in (1, 2) and row['thread'] > 0
        assert identity['main_begin_ns'] <= row['begin_ns'] <= row['end_ns'] <= identity['main_end_ns']
        assert len(row['grid']) == len(row['block']) == 3
        if row['kind'] == 1:
            assert row['function'] >= identity['image_base']
            assert all(isinstance(v, int) and v > 0 for v in row['grid'] + row['block'])
        else:
            assert row['function'] == 0
        threads[row['thread']].append(row)
    for thread in threads.values():
        thread.sort(key=lambda r: r['begin_ns'])
        assert all(a['end_ns'] <= b['begin_ns'] for a, b in zip(thread, thread[1:]))
    offset = lambda row: row['function'] - identity['image_base']
    addresses = {k: v['offset'] for k, v in binding['host_kernel_registration_addresses'].items()}
    embeds = sorted((x for x in api if x['kind'] == 1 and offset(x) == addresses['embedding']),
                    key=lambda x: x['begin_ns'])
    assert len(embeds) == 2 and embeds[0]['grid'] == [2048, 1, 1] and embeds[1]['grid'] == [1, 1, 1]
    assert embeds[0]['thread'] == embeds[1]['thread']
    first, end = embeds[0]['begin_ns'], embeds[1]['begin_ns']
    phase = [x for x in api if x['thread'] == embeds[0]['thread'] and first <= x['begin_ns'] < end]
    assert all(x['end_ns'] <= end for x in phase)
    role, other = ('candidate', 'native') if candidate else ('native', 'candidate')
    target = sorted((x for x in phase if x['kind'] == 1 and offset(x) == addresses[role]),
                    key=lambda x: x['begin_ns'])
    assert len(target) == 48 and not any(x['kind'] == 1 and offset(x) == addresses[other] for x in api)
    assert all(x['block'] == [256, 1, 1] and x['grid'][0] == 10 and x['grid'][2] == 1 for x in target)
    durations = [x['end_ns'] - x['begin_ns'] for x in target]
    observed = sum(x['end_ns'] - x['begin_ns'] for x in phase)
    assert observed <= end - first
    normalized = collections.Counter()
    for row in phase:
        key = offset(row) if row['kind'] == 1 else 0
        if key == addresses['candidate']: key = addresses['native']
        normalized[(row['kind'], key, tuple(row['grid']), tuple(row['block']))] += 1
    return dict(records=len(api), main_elapsed_ns=identity['main_end_ns']-identity['main_begin_ns'],
                prefill_host_region_ns=end-first, target_calls=48,
                target_host_api_ns=durations, first_target_host_api_ns=durations[0],
                remaining_target_host_api_ns=sum(durations[1:]),
                other_observed_host_api_ns=observed-sum(durations),
                unobserved_host_region_ns=end-first-observed,
                normalized_host_call_counts={str(k): v for k, v in sorted(normalized.items())},
                boundary='First prefill Embed launch entry to first decode Embed launch entry on the same host thread.',
                device_duration_measured=False, all_HIP_library_internal_calls_observed=False)
