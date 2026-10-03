# SPDX-License-Identifier: MIT
"""Rebuild the report from immutable collected receipts, without model execution."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import statistics

repo = Path(__file__).resolve().parents[4]
root = repo / 'evidence/dgx-hc-fusion-collected-r1'
model = root / 'hc-fusion-model-r1'
out = Path(__file__).resolve().parent
manifest = json.loads((model / 'collection-final-manifest.json').read_text())
for name, digest in manifest.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
window = json.loads((model / 'result.json').read_text())
post = json.loads((model / 'postflight-final.json').read_text())
assert window['exit_code'] == 0 and window['model_exit_code'] == 0
assert window['restored'] and not window['errors']
assert post['lease_free'] and post['collector_absent'] and post['reference_preserved']
assert all(identity['absent'] for identity in post['owned_identities'])
assert all(cap['unchanged'] for cap in post['capsules'])
assert len(post['qualification']) == 44
assert all(r['exit_code'] == 0 and r['child_exit_code'] == 0 for r in post['qualification'])
expected = json.loads((model / 'comparison-8192.json').read_text())['expected']
assert len(expected) == 32
trials, campaigns, distributions = [], [], []
for label in ['baseline', 'candidate']:
    data = json.loads((model / (label + '-tables') / 'summary.json').read_text())['primary']
    campaigns.append({'arm': label, **data['campaign']})
    assert len(data['runs']) == 6
    for run in data['runs']:
        req, timing = run['requests'][0], run['timing']
        assert len(run['requests']) == 1 and req['ids'] == expected
        assert req['outcome'] == 0 and req['outputs'] == 32 and req['position'] == 8223
        trials.append({'arm': label, 'trial': run['trial'], 'warmup': run['warmup'],
                       'prompt_tokens': 8192, 'outputs': req['outputs'],
                       'setup_s': timing['setup_ns'] / 1e9,
                       'prefill_s': req['prefill_to_sample_ns'] / 1e9,
                       'prefill_tps': req['prefill_to_sample_tps'],
                       'decode_intervals': 31, 'decode_s': req['inter_output_ns'] / 1e9,
                       'decode_tps': req['inter_output_tps'],
                       'generation_s': timing['generation_ns'] / 1e9,
                       'retirement_s': timing['retirement_ns'] / 1e9,
                       'position': req['position'], 'accounted_bytes': run['plan']['accounted_bytes']})
    measured = [r for r in trials if r['arm'] == label and not r['warmup']]
    assert len(measured) == 5
    distributions.append({'arm': label, **{key: {
        'median': statistics.median([r[key] for r in measured]),
        'min': min(r[key] for r in measured), 'max': max(r[key] for r in measured),
        'all': [r[key] for r in measured]}
        for key in ['prefill_s', 'prefill_tps', 'decode_s', 'decode_tps', 'generation_s']}})
    for name in ['runs.csv', 'summary.csv', 'campaign.csv', 'distributions.csv']:
        # Normalize only derived tables; raw native evidence is unchanged.
        (out / (label + '-' + name)).write_text((model / (label + '-tables') / name).read_text())
    shutil.copyfile(model / (label + '-8192.jsonl'), out / (label + '-8192.jsonl'))
profile_rows = [json.loads(line) for line in (model / 'profile-8192.jsonl').read_text().splitlines()]
requests = [r for r in profile_rows if r['event'] == 'request']
assert len(requests) == 1 and requests[0]['ids'] == expected and requests[0]['outcome'] == 0
assert profile_rows[-1]['event'] == 'complete' and profile_rows[-1]['exit_code'] == 0
for name in ['profile-phases.json', 'profile-8192.jsonl']:
    shutil.copyfile(model / name, out / name)
shutil.copyfile(root / 'hc-fusion-model-driver-r1/model-window.py', out / 'executed-model-window.py')
cases = []
for receipt in post['qualification']:
    parent = Path(receipt['path']).parent
    if parent.parts[0] != 'hc-fusion-r1':
        continue
    for line in (root / parent / 'command.log').read_text().splitlines():
        if not line.startswith('{'):
            continue
        row = json.loads(line)
        if row.get('scope') in ['synthetic-hc-operators', 'original-hc-synthetic-activations']:
            if parent.name.startswith(('hc-', 'original-')):
                assert all(row[k] for k in ['decomposed_exact', 'clear_guard_exact',
                                           'inplace_exact', 'chunk_exact', 'graph_exact', 'inputs_immutable'])
                assert row['fp64_max_bound_ratio'] < 1 and row['bf16_max_steps'] <= 1
                cases.append({'arm': parent.name, **row})
assert len(cases) == 26
(out / 'operator-cases.json').write_text(json.dumps(cases, indent=2) + '\n')
telemetry = [json.loads(line) for label in ['baseline', 'candidate', 'profile']
             for line in (model / (label + '-8192') / 'observations.jsonl').read_text().splitlines()]
assert all(not row['violations'] for row in telemetry)
verification = {
    'status': 'ORIGINAL_8K_HC_FUSION_FUNCTIONAL_PASS_PERFORMANCE_OPEN',
    'host': '192.168.5.158', 'gpu': 'GB10 cc12.1',
    'model': 'Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP',
    'model_revision': 'dadefa8066e3be900a0d148d0f5a2f4eb1cf6534',
    'tensorfold_pin': '191188075bca56a7c71074a79375eb4c1cb22e1c',
    'context_capacity': 262144, 'chunk': 2048, 'concurrency': 1, 'kv_bits': 8,
    'io_workers': 16, 'inference_owners': 1, 'output_limit': 32,
    'warmups_per_arm': 1, 'repetitions_per_arm': 5,
    'state_policy': 'fresh-session-per-trial',
    'baseline_executable_sha256': window['baseline_sha256'],
    'candidate_executable': json.loads((root / 'hc-fusion-r1/executable-sha256.json').read_text()),
    'model_window_exit_code': window['exit_code'],
    'original_arms_exit_codes': [a['exit_code'] for a in window['arms']],
    'all_13_output_id_sequences_equal': True, 'expected_output_ids': expected,
    'physical_input_sha256': window['prompt_sha256_i32_le']['8192'],
    'reference_preserved': post['reference_preserved'], 'reference_after': post['reference_after'],
    'reference_health': post['health'], 'lease': post['lease'], 'lease_free': post['lease_free'],
    'owned_identities_absent': len(post['owned_identities']),
    'collector_absent': post['collector_absent'], 'postflight_time_ns': post['time_ns'],
    'capsules': post['capsules'], 'collected_files_hash_verified': len(manifest),
    'gpu_peak_c': max(r['gpu_c'] for r in telemetry),
    'platform_peak_c': max(t['value_c'] for r in telemetry for t in r['temperatures']),
    'minimum_mem_available_bytes': min(r['available_bytes'] for r in telemetry),
    'native_debug_focused_ctest': '3/3 PASS', 'native_asan_ubsan_focused_ctest': '3/3 PASS',
    'synthetic_operator_cases': 16, 'original_weight_operator_cases': 10,
    'fused_and_decomposed_exact': True, 'cuda_memcheck': 'PASS',
    'cuda_initcheck': 'PASS', 'cuda_racecheck': 'PASS',
    'guards_graph_resident_bench': 'PASS', 'qualification_receipts': post['qualification'],
    'retained_failures': [], 'performance_improvement_established': False,
    'performance_target_met': False,
    'limitations': ['Same repetitive 8K prompt, serial arm order, uncontrolled filesystem/page cache and thermals',
                    'Separate single-trial profile has overhead and is excluded from medians',
                    'Five trials establish no significance or confidence interval',
                    'Historical baseline profile is a different campaign; no matched baseline trace',
                    'No new long-context, concurrency, HTTP, MTP/vision or matched TensorFold measurement']}
(out / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
(out / 'measurements.json').write_text(json.dumps({
    'scope': 'Original 8K C1 resident HC fusion comparison; qualification bound by verification.json',
    'campaigns': campaigns, 'trials': trials, 'distributions': distributions}, indent=2) + '\n')
with (out / 'measurements.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(trials[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(trials)
print(json.dumps({'verified_files': len(manifest), 'operator_cases': len(cases),
                  'qualification_receipts': len(post['qualification']),
                  'distributions': distributions, 'performance_target_met': False}, indent=2))
