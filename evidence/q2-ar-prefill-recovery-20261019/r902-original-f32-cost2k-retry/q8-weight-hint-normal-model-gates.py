# SPDX-License-Identifier: MIT
"""Normal-delivery event guards. These do not attest artifact/runtime custody.

GPU trace validation uses the retained qualified reader. Host observation is
checked independently: graph replay does not repeat host dispatch callbacks.
Importing this module never starts a process, model, device or remote action.
"""
from collections import Counter
import importlib.util
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    'normal_hint_qualified_trace', HERE / 'q8-weight-hint-model-trace.py')
trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace)

HINT_ROUTE = 13
HINT_POLICY = 14
TARGETS = {'ssm.input.stack': (16384, 2993204538),
           'attn.qkv.stack': (13312, 2675353268)}
ORDINARY_LAYER_CALLS = {'ssm.input.stack': 36, 'attn.qkv.stack': 12}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def one(events, name):
    values = [row for row in events if row.get('event') == name]
    require(len(values) == 1, 'Missing or duplicated event: ' + name)
    return values[0]


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def route_mask(value):
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{16}', value),
            'Invalid route mask')
    return int(value, 16)


def checked_plan(value, *, dispatched, mtp):
    require(type(value.get('abi')) is int and value['abi'] == 2 and
            value.get('supported') is True,
            'Unsupported kernel plan')
    scope = 'admitted-selection-and-host-dispatch' if dispatched else 'admitted-static-selection'
    require(value.get('launch_verified') is False and value.get('scope') == scope and
            value.get('provider') == 'qwen-dense', 'Host plan scope changed')
    require(value.get('host_dispatch_observed') is dispatched,
            'Host observation state changed')
    fingerprint = value.get('fingerprint')
    require(isinstance(fingerprint, str) and
            re.fullmatch(r'[0-9a-f]{16}', fingerprint) and int(fingerprint, 16),
            'Invalid plan fingerprint')
    entries = value.get('entries')
    require(isinstance(entries, list) and 0 < len(entries) <= 128,
            'Invalid plan entries')
    targets = {}
    identities = set()
    for row in entries:
        require(isinstance(row, dict), 'Invalid plan entry')
        require(row.get('phase') in ('prefill', 'decode'), 'Unknown matrix phase')
        identity = tuple(row.get(k) for k in
                         ('name', 'role', 'phase', 'storage_type', 'k', 'm', 'experts'))
        require(identity not in identities, 'Duplicated matrix binding')
        identities.add(identity)
        count = row.get('dispatch_count')
        require(integer(count) and count < 1 << 64, 'Invalid host dispatch count')
        mask = route_mask(row.get('observed_route_mask'))
        require((count == 0) == (mask == 0), 'Dispatch/mask disagreement')
        if not dispatched:
            require(count == mask == 0, 'Dispatch before ready observation')
        hint = bool(mask & (1 << HINT_ROUTE))
        eligible = row.get('name') in TARGETS and row.get('phase') == 'decode'
        if hint:
            require(dispatched and not mtp and eligible,
                    'Hint observed outside ordinary target decode')
            require(mask == 1 << HINT_ROUTE, 'Unexpected mixed target route')
        if eligible:
            m, role = TARGETS[row['name']]
            require(row.get('k') == 2560 and row.get('m') == m and
                    row.get('role') == role and row.get('storage_type') == 8 and
                    type(row.get('experts')) is int and row['experts'] == 1,
                    'Target storage/shape/role changed')
            require(row.get('requested') is True and row.get('compiled') is True and
                    row.get('selected_variant') == HINT_POLICY and
                    type(row.get('fallback_reason')) is int and
                    row['fallback_reason'] == 0, 'Normal hint not admitted')
            require(row['name'] not in targets, 'Ambiguous target role')
            if dispatched:
                require(count > 0, 'Target host caller was not reached')
                require(not hint if mtp else hint, 'Wrong target execution route')
            targets[row['name']] = row
        else:
            require(row.get('selected_variant') != HINT_POLICY,
                    'Hint admitted to unsupported role/phase')
    require(set(targets) == set(TARGETS), 'Required target role is missing')
    if dispatched and not mtp:
        factors = []
        for name, row in targets.items():
            quotient, remainder = divmod(row['dispatch_count'], ORDINARY_LAYER_CALLS[name])
            require(remainder == 0, 'Partial per-layer host observation')
            factors.append(quotient)
        require(len(set(factors)) == 1, 'Inconsistent host forward observations')
    return targets


def host_events(events, *, mtp, expected_identity, expected_physical_ids,
                expected_input_sha256):
    """Validate one 8K/TG4 C1 diagnostic; no throughput/quality certificate."""
    require(type(mtp) is bool and isinstance(events, list) and events,
            'Invalid diagnostic scope')
    identity = one(events, 'identity')
    require(identity == expected_identity, 'Frozen identity changed')
    fixed = {'suite': 'corpus-walk-core',
             'measurement_contract': 'core-corpus-walk-v2',
             'execution': 'shared-reactive-core', 'cohort_kind': 'independent-users',
             'mode': 'mtp' if mtp else 'ar', 'synthetic': False,
             'cache_policy': 'off', 'cache_budget_mode': 'off',
             'prefix_cache_bytes': 0, 'live_session_cache': False,
             'context_capacity': 262273, 'prefill_chunk': 2048,
             'prefill_capacity': 2048, 'users': 1, 'ctx_start': 8192,
             'ctx_max': 8192, 'step_incr': 2048, 'warmups': 0, 'repetitions': 1,
             'eos_policy': 'ignore', 'rope_scaling': 'yarn2'}
    for key, expected in fixed.items():
        require(type(identity.get(key)) is type(expected) and
                identity[key] == expected, 'Protocol changed: ' + key)
    require(bool(identity.get('mtp_model')) is mtp, 'MTP identity disagrees')
    require(events[-1] == {'event': 'complete', 'exit_code': 0} and
            type(events[-1]['exit_code']) is int, 'Client did not complete')
    require(len([r for r in events if r.get('event') == 'complete']) == 1,
            'Duplicated completion')
    inputs = one(events, 'input')
    require(type(inputs.get('prompt_tokens')) is int and inputs['prompt_tokens'] == 8192 and
            isinstance(expected_input_sha256, str) and
            re.fullmatch(r'[0-9a-f]{64}', expected_input_sha256) and
            inputs.get('physical_ids_sha256') == expected_input_sha256,
            'Physical input identity changed')
    require(inputs.get('physical_ids') == expected_physical_ids and
            len(expected_physical_ids) == 8192 and
            all(integer(x) and x < 248320 for x in expected_physical_ids),
            'Physical prompt changed')
    job = one(events, 'job')
    for key, expected in {'prompt_tokens': 8192, 'prefill_tokens': 8192,
                          'output_tokens': 4, 'prefill_calls': 4,
                          'prefill_chunk': 2048, 'prefill_capacity': 2048,
                          'user': 0, 'rep': 0, 'warmup': 0}.items():
        require(integer(job.get(key)) and job[key] == expected,
                'Physical job changed: ' + key)
    require(job.get('finish') == 'length' and
            integer(job.get('prefill_ns'), 1) and integer(job.get('decode_ns'), 1),
            'Invalid completed phase')
    output = job.get('output_ids')
    require(isinstance(output, list) and len(output) == 4 and
            all(integer(x) and x < 248320 for x in output), 'Invalid output count')
    for key in ('cached_tokens', 'live_cached_tokens', 'ssd_cached_tokens',
                'checkpoint_replayed_tokens'):
        require(type(job.get(key)) is int and job[key] == 0,
                'Unexpected cache/replay: ' + key)
    drafts, accepted = job.get('mtp_drafted_tokens'), job.get('mtp_accepted_tokens')
    require(integer(drafts) and integer(accepted) and accepted <= drafts,
            'Invalid MTP counters')
    require(drafts > 0 if mtp else drafts == accepted == 0,
            'MTP execution disagrees with requested regime')
    if not mtp:
        require(type(job.get('decode_calls')) is int and job['decode_calls'] == 4,
                'Ordinary forwards changed')
    point = one(events, 'walk_point')
    one(events, 'sample')
    for key, expected in {'point': 0, 'prompt_tokens': 8192, 'prefill_tokens': 8192,
                          'output_tokens': 4, 'cached_tokens': 0, 'replayed_tokens': 0,
                          'snapshot_payload_bytes': 0}.items():
        require(type(point.get(key)) is int and point[key] == expected,
                'Corpus point changed: ' + key)
    require(point.get('restore_method') == 'none' and
            integer(point.get('prefill_ns'), 1) and integer(point.get('decode_ns'), 1),
            'Invalid corpus point')
    ready = one(events, 'core_ready')['kernel_plan']
    final = one(events, 'kernel_dispatch')['kernel_plan']
    require(events.index(one(events, 'core_ready')) < events.index(job) <
            events.index(one(events, 'kernel_dispatch')), 'Observation order changed')
    checked_plan(ready, dispatched=False, mtp=mtp)
    targets = checked_plan(final, dispatched=True, mtp=mtp)
    require(ready['fingerprint'] == final['fingerprint'],
            'Selection changed after model readiness')
    fields = ('name', 'role', 'phase', 'storage_type', 'k', 'm', 'experts',
              'requested', 'compiled', 'selected_variant', 'fallback_reason')
    require([{k: x.get(k) for k in fields} for x in ready['entries']] ==
            [{k: x.get(k) for k in fields} for x in final['entries']],
            'Admitted catalog changed after readiness')
    return dict(host_contract_checked=True, mode='mtp' if mtp else 'ordinary-ar',
                host_dispatch_counts={k: x['dispatch_count'] for k, x in targets.items()},
                host_counts_are_not_GPU_replay_counts=True,
                artifact_custody_checked=False, GPU_launch_verified=False,
                normal_artifact_promoted=False, performance_assessed=False,
                quality_assessed=False)


def ordinary_trace(rows, reference_census):
    proof = trace.check(rows, True)
    require(trace.normalized(proof) == reference_census,
            'Other kernel counts/geometry changed')
    return proof


def mtp_trace_exclusion(rows):
    """Only absence of this exact bound hint; not a complete MTP trace audit."""
    require(isinstance(rows, list) and rows, 'Missing MTP trace')
    names = Counter()
    for row in rows:
        name = row.get('Kernel_Name')
        require(isinstance(name, str) and bool(name), 'Missing kernel name')
        values = [row.get('Start_Timestamp'), row.get('End_Timestamp')]
        require(all(type(x) is int or
                    (isinstance(x, str) and re.fullmatch(r'[0-9]+', x)) for x in values),
                'Invalid kernel interval type')
        start, end = map(int, values)
        require(0 <= start < end < 1 << 64, 'Invalid kernel interval')
        names[name] += 1
    require(names[trace.HINT] == 0, 'Hint kernel reached during MTP')
    return dict(exact_hint_absent=True, trace_rows=len(rows),
                complete_MTP_trace_audited=False, artifact_custody_checked=False,
                performance_assessed=False, quality_assessed=False)
