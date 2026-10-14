# SPDX-License-Identifier: MIT
"""Reproduce offline tables from retained native .158 GPU evidence."""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import statistics
import sys

import numpy as np

p = argparse.ArgumentParser(__doc__)
p.add_argument('--evidence', type=Path, required=True)
args = p.parse_args()
root = args.evidence.resolve()
out = Path(__file__).resolve().parent
repo = out.parents[3]


def read(path):
    return json.loads(path.read_text())


def write(name, data):
    (out / name).write_text(json.dumps(data, indent=2) + '\n')


collection = read(root / 'collection.json')
post = read(root / 'native-sampling-postflight-r1.json')
assert post['exit_code'] == 0 and post['gpu_free'] and post['reference_stopped']
assert post['reference_configuration_preserved'] and post['collector_absent']
for name, digest in collection['files'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
write('collection.json', collection)
write('postflight.json', post)
model = root / 'native-sampling-model-r1'
window = read(model / 'result.json')
assert window['exit_code'] == 0 and len(window['arms']) == 6
upstream = read(model / 'upstream-equivalence.json')
assert upstream['prose']['first_mismatch'] == 20
assert not upstream['prose']['original_imported_full_ids_equal']
assert upstream['128k']['original_imported_full_ids_equal']

campaigns, trials, summaries, telemetry = [], [], [], []
for arm in window['arms']:
    name = arm['name']
    rows = [json.loads(line) for line in (model / (name + '.jsonl')).read_text().splitlines()]
    plan = next(r for r in rows if r['event'] == 'plan')
    loaded = next(r for r in rows if r['event'] == 'loaded')
    complete = rows[-1]
    assert complete['event'] == 'complete' and complete['exit_code'] == 0
    markers = [r for r in rows if r['event'] == 'trial']
    runs = [r for r in rows if r['event'] == 'run']
    requests = [r for r in rows if r['event'] == 'request']
    assert len(markers) == len(runs) == len(requests) == complete['trials']
    workload, sampling = name.split('-')
    equivalent = read(model / (workload + '-equivalence.json'))
    assert equivalent['full_native_host_device_ids_equal']
    for marker, run, q in zip(markers, runs, requests):
        assert run['status'] == q['outcome'] == 0 and run['sampling_backend'] == sampling
        assert q['ids'] == equivalent['ids'] and len(q['ids']) == q['outputs']
        assert q['prefill_to_sample_ns'] == q['ttft_ns'] == q['token_ns'][0]
        assert q['last_output_ns'] == q['token_ns'][-1]
        pp = q['ttft_ns'] / 1e9
        tg = (q['last_output_ns'] - q['ttft_ns']) / 1e9
        trials.append({'arm': name, 'workload': workload, 'sampling_backend': sampling,
                       'trial': marker['trial'], 'warmup': marker['warmup'],
                       'prompt_tokens': q['prompt_tokens'], 'outputs': q['outputs'],
                       'effective_chunk': plan['chunk'], 'prefill_s': pp,
                       'prefill_tps': q['prompt_tokens'] / pp,
                       'decode_s': tg, 'decode_tps': (q['outputs'] - 1) / tg,
                       'first_to_last_s': q['last_output_ns'] / 1e9,
                       'generation_s': run['generation_ns'] / 1e9,
                       'setup_s': run['setup_ns'] / 1e9,
                       'retirement_s': run['retirement_ns'] / 1e9})
    measured = [t for t in trials if t['arm'] == name and not t['warmup']]
    summaries.append({'arm': name, 'workload': workload, 'sampling_backend': sampling,
                      'count': len(measured), **{k: {
                          'median': statistics.median([t[k] for t in measured]),
                          'min': min(t[k] for t in measured),
                          'max': max(t[k] for t in measured),
                          'all': [t[k] for t in measured]}
                          for k in ['prefill_s', 'prefill_tps', 'decode_s', 'decode_tps',
                                    'first_to_last_s', 'setup_s', 'retirement_s']}})
    campaigns.append({'arm': name, 'load_s': loaded['load_ns'] / 1e9,
                      'shared_setup_s': loaded['shared_setup_ns'] / 1e9,
                      'campaign_s': complete['campaign_ns'] / 1e9,
                      'warmups': plan['warmups'], 'repetitions': plan['repetitions'],
                      'plan': plan})
    telemetry.extend(json.loads(line) for line in
                     (model / name / 'observations.jsonl').read_text().splitlines())
    shutil.copyfile(model / (name + '.jsonl'), out / (name + '.jsonl'))
assert len(trials) == 26 and all(not r['violations'] for r in telemetry)
write('measurements.json', {'campaigns': campaigns, 'trials': trials, 'distributions': summaries})
for filename, data in [('measurements.csv', trials), ('campaigns.csv', [
        {k: v for k, v in c.items() if k != 'plan'} for c in campaigns])]:
    with (out / filename).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
write('upstream-equivalence.json', upstream)
write('executed-model-window.json', window)
shutil.copyfile(root / 'native-sampling-driver-r1/model-window-r2.py', out / 'executed-model-window.py')

# Analyze captured logits with the unchanged upstream NumPy rule. This is
# offline row analysis, not a local model run or substitute for native tests.
diagnostic = root / 'native-sampling-diagnostic-r1'
assert read(diagnostic / 'result.json')['exit_code'] == 0
module_path = repo / 'third_party/tensorfold-path/src/tensorfold/engine/exact_sampling.py'
spec = importlib.util.spec_from_file_location('retained_original_sampler', module_path)
sampler = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sampler
spec.loader.exec_module(sampler)
captured, raw_hashes, replay = {}, {}, {}
for name in ['native', 'original']:
    raw = (diagnostic / (name + '-logits.bf16')).read_bytes()
    assert len(raw) == 248320 * 2
    raw_hashes[name] = hashlib.sha256(raw).hexdigest()
    row = (np.frombuffer(raw, dtype='<u2').astype(np.uint32) << 16).view(np.float32)
    assert np.isfinite(row).all()
    captured[name] = row
    ids = np.arange(len(row), dtype=np.int64)
    order = np.lexsort((ids, -row))[:20]
    values = row[order].astype(np.float64)
    mass = np.exp(values - values.max())
    mass /= mass.sum()
    keep = int(np.searchsorted(np.cumsum(mass), .95) + 1)
    score = values - np.log(-np.log(sampler.uniform(1234, 84, ids[order])))
    replay[name] = {'upstream_rule_on_captured_row': sampler.choose(
        row, ids, 84, sampler.Sampling(1234, 1, 20, .95)), 'nucleus_count': keep,
        'nucleus': [{'id': int(order[i]), 'logit': float(values[i]),
                     'probability': float(mass[i]), 'gumbel_score': float(score[i])}
                    for i in range(keep)]}
assert replay['native']['upstream_rule_on_captured_row'] == 2582
assert replay['original']['upstream_rule_on_captured_row'] == 1144
original_ids = read(diagnostic / 'original.json')['requests'][0]['ids']
native_rows = [json.loads(line) for line in (diagnostic / 'native.jsonl').read_text().splitlines()]
native_ids = next(r['ids'] for r in native_rows if r['event'] == 'request')
assert native_ids[:20] == original_ids[:20] == upstream['prose']['original'][:20]
assert len(native_ids) == len(original_ids) == 21 and native_ids[20] != original_ids[20]
delta = captured['native'].astype(np.float64) - captured['original'].astype(np.float64)
write('logits-diagnostic.json', {
    'scope': 'Observed original/native GPU logits at first sampled prose mismatch; no performance evidence',
    'absolute_position': 84, 'output_ordinal_zero_based': 20, 'identical_prior_output_ids': 20,
    'vocab': 248320, 'format': 'BF16 little-endian', 'row_sha256': raw_hashes,
    'exact_values': int((delta == 0).sum()), 'max_abs': float(np.max(np.abs(delta))),
    'rms': math.sqrt(float(np.mean(delta * delta))), 'sampler_replay': replay,
    'conclusion': 'Unchanged upstream draw reproduces both tokens from their respective rows; forward numerical parity remains open'})
for name in ['capture.c', 'capture-original.py', 'diagnostic.py']:
    shutil.copyfile(root / 'native-sampling-driver-r1' / name, out / ('executed-' + name))

qualification = []
for name in ['native-sampling-build-r4/debug', 'native-sampling-build-r4/release',
             'native-sampling-build-r4/asan', 'native-sampling-cuda-build-r1',
             'native-sampling-gpu-r1/sampler', 'native-sampling-gpu-r1/generation',
             'native-sampling-gpu-r1/session', 'native-sampling-gpu-r1/sampling-memcheck',
             'native-sampling-gpu-r1/sampling-initcheck',
             'native-sampling-gpu-r2/generation-memcheck',
             'native-sampling-gpu-r2/sampling-racecheck',
             'native-sampling-gpu-r3/sampling-racecheck']:
    receipt = read(root / name / 'result.json')
    assert receipt['exit_code'] == receipt['container_exit_code'] == 0
    assert receipt['container_removed']
    qualification.append({'path': name, 'exit_code': 0, 'container_exit_code': 0,
                          'argv': receipt['argv']})
    if name.startswith('native-sampling-build-r4'):
        assert '100% tests passed, 0 tests failed out of 7' in (root / name / 'command.log').read_text()
failures = []
for name in ['native-sampling-build-r1/debug', 'native-sampling-build-r3/debug',
             'native-sampling-gpu-r1/sampling-racecheck']:
    r = read(root / name / 'result.json')
    failures.append({'path': name, 'exit_code': r['exit_code'],
                     'container_exit_code': r['container_exit_code'], 'errors': r['errors']})
write('verification.json', {
    'status': 'NATIVE_GPU_SAMPLING_FUNCTIONAL_PASS_FORWARD_PARITY_AND_PERFORMANCE_OPEN',
    'host': '192.168.5.158', 'gpu_uuid': post['gpu_uuid'], 'gpu': 'GB10 cc12.1',
    'model': 'Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP',
    'model_revision': 'dadefa8066e3be900a0d148d0f5a2f4eb1cf6534',
    'runtime_source_capsule': 'c96f78d2659355ce',
    'latest_cpu_source_capsule': '4bf53b550b682db8',
    'compiled_runtime_paths_unchanged': collection['compiled_runtime_paths_unchanged'],
    'executable_sha256': window['executable_sha256'], 'capsules': post['capsules'],
    'context_capacity': 262144, 'max_chunk': 2048, 'concurrency': 1, 'kv_bits': 8,
    'io_workers': 16, 'inference_owners': 1, 'drafts': False, 'prefix_reuse': False,
    'native_requests': len(trials), 'all_native_host_device_output_ids_equal': True,
    'full_128k_256_ids_equal_upstream': True, 'sampled_prose_first_mismatch': 20,
    'diagnostic_position': 84, 'native_debug_ctest': '7/7 PASS',
    'native_release_ctest': '7/7 PASS', 'native_asan_ubsan_ctest': '7/7 PASS',
    'synthetic_host_device_token_error_checks': 2160,
    'racecheck_scope': 'Two complete full-vocabulary kernel launches at T1/K64; additional T0/K1 pair',
    'qualification': qualification, 'retained_failures': failures,
    'model_arms_exit_codes': [a['exit_code'] for a in window['arms']],
    'model_window_exit_code': window['exit_code'], 'diagnostic_exit_code': 0,
    'reference_stopped': post['reference_stopped'],
    'reference_configuration_preserved': post['reference_configuration_preserved'],
    'lease': post['lease'], 'lease_free_before_postflight': post['lease_free_before_acquire'],
    'owned_identities_absent': post['owned_identities_absent'],
    'collector_absent': post['collector_absent'], 'postflight_time_ns': post['time_ns'],
    'collected_files_hash_verified': len(collection['files']), 'archive': post['archive'],
    'gpu_peak_c': max(r['gpu_c'] for r in telemetry),
    'platform_peak_c': max(t['value_c'] for r in telemetry for t in r['temperatures']),
    'minimum_gpu_thermal_headroom_c': min(r['gpu_thermal_margin_c'] for r in telemetry),
    'minimum_mem_available_bytes': min(r['available_bytes'] for r in telemetry),
    'maximum_fan_level': max(r['fan']['level'] for r in telemetry),
    'performance_target_met': False, 'forward_quality_parity_established': False,
    'limitations': ['Serial host then device arms; page cache, clocks and thermals uncontrolled',
                    'Short and 8K medians use five trials after one warmup; 128K uses one observation per arm',
                    'Original performance controls are in earlier windows, not an interleaved comparison',
                    'Greedy counting token identity does not close sampled-prose forward numerical parity',
                    'No causal reactive gain, native batching, graph replay, HTTP, MTP or vision result']})
print(json.dumps({'verified_files': len(collection['files']), 'requests': len(trials),
                  'sampled_prose_forward_parity': False, 'performance_target_met': False}))
