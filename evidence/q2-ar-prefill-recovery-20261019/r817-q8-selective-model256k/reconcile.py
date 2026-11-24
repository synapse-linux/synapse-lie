# SPDX-License-Identifier: MIT
"""Preserve the actual model selection failure independently of retirement."""
import collections
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = read(H / 'window-plan.json')
    r = H / p['label']
    strong, release = read(r / 'strong-closure.json'), read(r / 'release.json')
    verified, external = read(H / 'verification.json'), read(H / 'external-check.json')
    assert sha(r / 'plan.json') == sha(H / 'window-plan.json') == strong['plan_sha256'] == release['plan_sha256']
    assert sha(r / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
    assert sha(r / 'release.json') == verified['release_sha256'] == external['release_sha256']
    assert not strong['passed'] and not release['passed'] and release['future_grant'] is False
    assert verified['external_passed'] and external['passed'] and external['receipts_match']
    assert external['boot_matches'] and external['model_metadata_unchanged']
    assert len(external['scans']) == 2
    assert all(not x['owned_pids'] and not x['kfd'] and not any(x['groups'].values()) for x in external['scans'])
    assert len(strong['artifact_hashes']) == verified['artifact_hashes_verified'] == 50
    for name, pin in strong['artifact_hashes'].items():
        f = R / p['local_inputs'][name] if name in ('qwen-control', 'qwen-candidate') else r / name
        assert sha(f) == pin, name
    assert strong['commands'] == [dict(case=p['cases'][i], index=i, actual_exit_code=i) for i in (0, 1)]
    assert read(H / 'actual-window-driver-result.json')['actual_child_exit_code'] == 1
    assert read(H / (p['label'] + '-launch.json'))['actual_exit_code'] == 1
    spec = importlib.util.spec_from_file_location('frozen_R817_profile_method', r / 'profile-review.py')
    method = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(method)
    binding = read(r / 'binding.json')
    arms = {}
    outputs = []
    for i, arm in enumerate(('control', 'candidate')):
        stem = str(i) + '-profile-' + arm + '-8192'
        rows = [json.loads(line) for line in (r / (stem + '.jsonl')).read_text().splitlines()]
        assert rows[-1] == dict(event='complete', exit_code=0)
        job, = [x for x in rows if x['event'] == 'job']
        assert job['output_tokens'] == job['decode_calls'] == 4
        assert len(job['output_ids']) == 4 and not job['mtp_drafted_tokens'] and not job['mtp_accepted_tokens']
        outputs.append(job['output_ids'])
        trace, = (r / (stem + '-profile')).rglob('*_kernel_trace.csv')
        counts = collections.Counter(x['Kernel_Name'] for x in csv.DictReader(trace.open()))
        assert counts[p['candidate_kernel']] == 0
        catalog, = [x['kernel_plan'] for x in rows if x['event'] == 'kernel_dispatch']
        targets = [e for e in catalog['entries'] if e['phase'] == 'decode' and e['name'] in ('indexer.k', 'indexer.q', 'shared.down')]
        assert len(targets) == 3
        assert all(e['selected_variant'] == (13 if i else 8) and int(e['observed_route_mask'], 16) == 4 for e in targets)
        images = read(r / (stem + '-images/loaded-codeobjects.json'))
        assert images['passed'] is (i == 0)
        refused = []
        for name, check in [('trace_selection', lambda: method.trace_check(trace, bool(i), p, 8192)),
                            ('catalog_selection', lambda: method.catalog_check(rows, bool(i), binding))]:
            try:
                check()
            except AssertionError:
                assert i == 1
                refused.append(name)
            else:
                assert i == 0
        if i:
            assert refused == ['trace_selection', 'catalog_selection']
        arms[arm] = dict(actual_exit=read(r / (stem + '-exit.json')), host_roles=targets,
            actual_CU_calls=0, loaded_images=images, independent_rejections=refused,
            trace_sha256=sha(trace), complete_original_client_records=True)
    assert outputs[0] == outputs[1]
    out = dict(schema='lie.q8-selective-model-selection-failure.v1',
        passed=False, failure_evidence_verified=True, label=p['label'], plan_sha256=sha(H / 'window-plan.json'),
        actual_workload_exit=1, control_diagnostic_exit=0, candidate_diagnostic_exit=1,
        failure='Admitted CU policy never reaches CU: ordinary-decode defaults remain false at indexer/shared caller edges; native execution only.',
        original_outputs_equal=outputs[0] == outputs[1], candidate_actual_CU_calls=0,
        warmup_or_ABBA_started=False, model_performance_measured=False, quality_assessed=False,
        arms=arms, artifact_hashes_verified=50, external_retirement_passed=True,
        strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
        released_at=release['released_at'], normal_selected='R757', normal_promoted=False,
        future_grant=False, source_change_required='Propagate existing ordinary-AR semantic flag at all three actual qualified role call chains; preserve default-false MTP/prefill and native fallback.')
    (H / 'analysis.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'arms'}))


if __name__ == '__main__':
    main()
