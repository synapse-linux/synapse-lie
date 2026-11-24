# SPDX-License-Identifier: MIT
"""Saved-trace replay and synthetic host metadata; no new model/GPU execution."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'normal_hint_guards', R / 'tools/qualification/q8-weight-hint-normal-model-gates.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
H = R / 'evidence/q2-ar-prefill-recovery-20261019/r876-normal-model-route-gates'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    require_mask = ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')
    assert all(os.environ.get(k) == '-1' for k in require_mask)
    output = H / (sys.argv[1] if len(sys.argv) == 2 else 'method-result.json')
    assert output.parent == H and not output.exists()
    cc = shutil.which('clang'); assert cc
    header_source = R / 'tools/qualification/q8-hint-normal-model-header-contract.c'
    argv = [cc, '-std=c17', '-fsyntax-only', '-I' + str(R / 'include'), str(header_source)]
    with (H / 'header-contract.stdout').open('xb') as out, (H / 'header-contract.stderr').open('xb') as err:
        contract = subprocess.run(argv, stdout=out, stderr=err, timeout=30)
    with (H / 'header-contract-exit.json').open('x') as f:
        json.dump(dict(argv=argv, actual_exit_code=contract.returncode,
            compiler_sha256=sha(Path(cc).resolve()),
            source_sha256=sha(header_source)), f, indent=2); f.write('\n')
    assert contract.returncode == 0
    old = R / 'evidence/q2-ar-prefill-recovery-20261019/r869-q8-weight-hint-symmetric-model-route'
    plan = json.loads((old / 'window-plan.json').read_bytes())
    root = old / plan['label']
    verified = json.loads((old / 'verification.json').read_bytes())
    assert verified['passed'] and verified['external_passed']
    strong = json.loads((root / 'strong-closure.json').read_bytes())
    assert sha(root / 'strong-closure.json') == verified['strong_sha256']
    assert sha(root / 'release.json') == verified['release_sha256']
    saved = json.loads((root / 'independent-review.json').read_bytes())
    pins = {}; rows_by_mode = {}; events_by_mode = {}; graph = []
    for i, label in enumerate(('native', 'hint')):
        stem = str(i) + '-' + plan['case_specs'][i]['name']
        file = root / (stem + '.jsonl')
        kernel, = (root / (stem + '-profile')).rglob('*_kernel_trace.csv')
        api, = (root / (stem + '-profile')).rglob('*_hip_api_trace.csv')
        for path in (file, kernel, api):
            relative = str(path.relative_to(root))
            assert sha(path) == strong['artifact_hashes'][relative]
            pins[str(path.relative_to(R))] = sha(path)
        rows = g.trace.shared.load(kernel)
        proof = g.trace.check(rows, bool(i))
        assert proof == saved['case_results'][i]['trace']
        census = g.trace.normalized(proof)
        if i: assert census == reference
        else: reference = census
        graph.append(g.trace.graph_api(api, rows, bool(i)))
        assert graph[-1]['actual_eager_Q8_observed'] and graph[-1]['actual_graph_replay_and_Q8_observed']
        rows_by_mode[label] = rows
        events_by_mode[label] = [json.loads(x) for x in file.read_text().splitlines()]
    old_hint = events_by_mode['hint']
    inp = g.one(old_hint, 'input')
    expected_ids = inp['physical_ids']
    input_sha = inp['physical_ids_sha256']

    def host(events, mtp=False, expected_identity=None):
        return g.host_events(events, mtp=mtp,
            expected_identity=expected_identity or g.one(events, 'identity'),
            expected_physical_ids=expected_ids, expected_input_sha256=input_sha)

    rejected = []

    def refuse(name, action):
        try: action()
        except (AssertionError, ValueError, TypeError, KeyError): rejected.append(name)
        else: raise AssertionError('Accepted invalid evidence: ' + name)

    refuse('actual-private-R869-host-plan-is-not-normal-admission', lambda: host(old_hint))
    refuse('actual-native-trace-is-not-selected-hint',
           lambda: g.ordinary_trace(rows_by_mode['native'], reference))
    ordinary_gpu = g.ordinary_trace(rows_by_mode['hint'], reference)
    assert ordinary_gpu['actual_Q8_kernel_calls'] == 192

    # This transforms metadata ONLY. It is NOT an actual normal-model result.
    normal = copy.deepcopy(old_hint)
    for event in ('core_ready', 'kernel_dispatch'):
        p = g.one(normal, event)['kernel_plan']
        p['fingerprint'] = '0123456789abcdef'
        for entry in p['entries']:
            if entry['name'] in g.TARGETS and entry['phase'] == 'decode':
                entry['selected_variant'] = 14
                if event == 'kernel_dispatch': entry['observed_route_mask'] = '0000000000002000'
    positive = host(normal)
    assert positive['host_dispatch_counts'] == {'ssm.input.stack': 72, 'attn.qkv.stack': 24}
    assert sum(positive['host_dispatch_counts'].values()) == 96 != ordinary_gpu['actual_Q8_kernel_calls']
    assert positive['GPU_launch_verified'] is False and positive['artifact_custody_checked'] is False

    def mutate(name, edit, *, mtp=False):
        trial = copy.deepcopy(mtp_case if mtp else normal)
        edit(trial)
        refuse(name, lambda: host(trial, mtp))

    def target(events, event='kernel_dispatch', phase='decode'):
        return next(e for e in g.one(events, event)['kernel_plan']['entries']
                    if e['name'] == 'ssm.input.stack' and e['phase'] == phase)

    for field, value in [('selected_variant', 8), ('storage_type', 1), ('k', 4096),
                         ('m', 13312), ('role', 1), ('experts', True),
                         ('requested', False), ('compiled', False),
                         ('fallback_reason', False), ('dispatch_count', 0),
                         ('dispatch_count', True), ('dispatch_count', 1 << 64),
                         ('observed_route_mask', '0000000000000800'),
                         ('observed_route_mask', '0000000000002004'),
                         ('observed_route_mask', '2000')]:
        mutate('target-' + field + '-' + str(value),
               lambda e, k=field, v=value: target(e).__setitem__(k, v))
    mutate('hint-in-prefill-mask', lambda e: target(e, phase='prefill').update(
        dispatch_count=1, observed_route_mask='0000000000002000'))
    mutate('hint-admitted-prefill', lambda e: target(e, phase='prefill').update(selected_variant=14))
    mutate('hint-before-first-request', lambda e: target(e, 'core_ready').update(
        dispatch_count=1, observed_route_mask='0000000000002000'))
    mutate('missing-target', lambda e: g.one(e, 'kernel_dispatch')['kernel_plan']['entries'].remove(target(e)))
    mutate('duplicated-target', lambda e: g.one(e, 'kernel_dispatch')['kernel_plan']['entries'].append(copy.deepcopy(target(e))))
    mutate('changed-fingerprint', lambda e: g.one(e, 'kernel_dispatch')['kernel_plan'].update(fingerprint='fedcba9876543210'))
    mutate('host-claims-GPU-launch', lambda e: g.one(e, 'kernel_dispatch')['kernel_plan'].update(launch_verified=True))
    mutate('wrong-input-hash', lambda e: g.one(e, 'input').update(physical_ids_sha256='0' * 64))
    mutate('changed-physical-ID', lambda e: g.one(e, 'input')['physical_ids'].__setitem__(0, (expected_ids[0]+1) % 248320))
    mutate('wrong-job-context', lambda e: g.one(e, 'job').update(prompt_tokens=2048))
    mutate('cache-use', lambda e: g.one(e, 'job').update(cached_tokens=8192))
    mutate('missing-corpus-point', lambda e: e.remove(g.one(e, 'walk_point')))
    mutate('wrong-corpus-depth', lambda e: g.one(e, 'walk_point').update(prompt_tokens=2048))
    mutate('snapshot-restore', lambda e: g.one(e, 'walk_point').update(restore_method='snapshot'))
    mutate('nonzero-client-exit', lambda e: e[-1].update(exit_code=1))
    mutate('boolean-client-exit', lambda e: e[-1].update(exit_code=False))
    mutate('duplicate-completion', lambda e: e.append(copy.deepcopy(e[-1])))
    mutate('ready-after-job', lambda e: e.append(e.pop(e.index(g.one(e, 'core_ready')))))
    mutate('fake-MTP-in-ordinary', lambda e: g.one(e, 'job').update(mtp_drafted_tokens=1))
    mutate('wrong-context-capacity', lambda e: g.one(e, 'identity').update(context_capacity=8192))
    mutate('boolean-users', lambda e: g.one(e, 'identity').update(users=True))
    mutate('float-plan-ABI', lambda e: g.one(e, 'kernel_dispatch')['kernel_plan'].update(abi=2.0))
    mutate('wrong-ready-scope', lambda e: g.one(e, 'core_ready')['kernel_plan'].update(scope='admitted-selection-and-host-dispatch'))
    mutate('partial-layer-observation', lambda e: target(e).update(dispatch_count=71))
    mutate('inconsistent-host-forward-count', lambda e: target(e).update(dispatch_count=36))
    mutate('unknown-matrix-phase', lambda e: target(e).update(phase='unknown'))
    def oversized(events):
        plan = g.one(events, 'kernel_dispatch')['kernel_plan']
        while len(plan['entries']) < 129:
            item = copy.deepcopy(plan['entries'][0]); item['role'] = len(plan['entries']) + 1
            plan['entries'].append(item)
    mutate('oversized-plan', oversized)

    mtp_case = copy.deepcopy(normal)
    g.one(mtp_case, 'identity').update(mode='mtp', mtp_model=plan['model_path'])
    g.one(mtp_case, 'job').update(mtp_drafted_tokens=3, mtp_accepted_tokens=1)
    for entry in g.one(mtp_case, 'kernel_dispatch')['kernel_plan']['entries']:
        if entry['name'] in g.TARGETS and entry['phase'] == 'decode':
            entry['observed_route_mask'] = '0000000000000004'
    mtp_host = host(mtp_case, True)
    assert mtp_host['GPU_launch_verified'] is False
    # Native AR rows exercise the exclusion predicate ONLY, not MTP completeness.
    excluded = g.mtp_trace_exclusion(rows_by_mode['native'])
    assert excluded['complete_MTP_trace_audited'] is False
    refuse('actual-hint-trace-refuses-MTP-exclusion', lambda: g.mtp_trace_exclusion(rows_by_mode['hint']))
    refuse('empty-MTP-trace', lambda: g.mtp_trace_exclusion([]))
    refuse('missing-MTP-kernel-name', lambda: g.mtp_trace_exclusion([{'Start_Timestamp': '1', 'End_Timestamp': '2'}]))
    refuse('zero-MTP-kernel-duration', lambda: g.mtp_trace_exclusion([{'Kernel_Name': 'fixed-test', 'Start_Timestamp': '2', 'End_Timestamp': '2'}]))
    for value in (True, 1.5, '1.5', -1, 1 << 64):
        refuse('invalid-MTP-timestamp-' + str(value), lambda v=value: g.mtp_trace_exclusion(
            [{'Kernel_Name': 'fixed-test', 'Start_Timestamp': v,
              'End_Timestamp': (1 << 64) + 1 if v == 1 << 64 else 2}]))
    mutate('MTP-hint-host-route', lambda e: target(e).update(observed_route_mask='0000000000002000'), mtp=True)
    mutate('MTP-no-drafts', lambda e: g.one(e, 'job').update(mtp_drafted_tokens=0, mtp_accepted_tokens=0), mtp=True)
    mutate('MTP-impossible-accepted-count', lambda e: g.one(e, 'job').update(mtp_accepted_tokens=4), mtp=True)
    source = ['tools/qualification/q8-weight-hint-normal-model-gates.py',
              'tools/qualification/test-q8-weight-hint-normal-model-gates.py',
              'tools/qualification/q8-hint-normal-model-header-contract.c',
              'tools/qualification/q8-weight-hint-model-trace.py',
              'tools/qualification/indexer-word-model-trace.py',
              'include/lie/qwen_matrix.h', 'include/lie/kernel_plan.h',
              'src/kernel_plan_json.c', 'src/models/qwen_kernel_plan.c',
              'adapters/gufo_matrix_plan.hpp']
    result = dict(passed=True, CPU_only=True, actual_saved_R869_trace_replays=2,
        synthetic_future_normal_host_contracts=2, rejected_controls=rejected,
        header_contract_actual_exit_code=contract.returncode,
        real_R869_host_observations=96, real_R869_GPU_dispatches=192,
        real_R869_graph_observations=graph,
        historical_native_trace_proves_only_exact_hint_absence=True,
        MTP_model_execution=False, actual_normal_model_verified=False,
        source_sha256={name: sha(R / name) for name in source}, input_sha256=pins,
        new_GPU_work=False, new_model_request=False, new_numerical_variant=False,
        performance_assessed=False, quality_assessed=False, future_grant=False)
    with output.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps({k: result[k] for k in ('passed', 'CPU_only',
        'actual_saved_R869_trace_replays', 'synthetic_future_normal_host_contracts',
        'actual_normal_model_verified', 'new_GPU_work')}))
    print(json.dumps(dict(rejected_controls=len(rejected))))


if __name__ == '__main__':
    main()
