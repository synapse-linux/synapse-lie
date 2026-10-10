#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild the complete-path report from retained, verified original evidence."""
from pathlib import Path
import csv
import hashlib
import json
import statistics

here = Path(__file__).resolve().parent
root = here.parents[3]
raw = root / 'evidence/tensorfold-path-collected-r1'
proof = raw / 'tensorfold-path-model-r2'
collection = json.loads((proof / 'collection-final-manifest.json').read_text())
for name, digest in collection.items():
    assert hashlib.sha256((raw / name).read_bytes()).hexdigest() == digest, name
window = json.loads((proof / 'result.json').read_text())
assert window['exit_code'] == 0 and window['restored'] and not window['errors']
comparison = json.loads((proof / 'comparison-8192.json').read_text())
assert comparison['output_ids_equal'] and len(comparison['expected']) == 32
measurements, arms = [], {}
for label in ['python-direct', 'c17-embedded']:
    rows = [json.loads(line) for line in (proof / (label + '.jsonl')).read_text().splitlines()]
    loaded = rows[0]
    assert loaded['event'] == 'loaded' and loaded['source_pin'] == '191188075bca56a7c71074a79375eb4c1cb22e1c'
    assert loaded['context'] == 262144 and loaded['slots'] == 5 and loaded['kv'] == 'int8'
    assert loaded['prefill_rows'] == 2048 and not loaded['graphs'] and len(loaded['patches']) == 8
    assert rows[-1]['event'] == 'complete' and rows[-1]['exit_code'] == 0
    trials = []
    for trial in range(6):
        marker, data = rows[1 + 2 * trial:3 + 2 * trial]
        assert marker['event'] == 'trial_begin' and marker['trial'] == trial and marker['mode'] == label
        assert marker['warmup'] == (trial == 0)
        assert data['event'] == 'trial' and data['concurrency'] == 1 and not data['draft'] and data['temperature'] == 0
        assert len(data['requests']) == 1
        request = data['requests'][0]
        stats = request['upstream_stats']
        assert request['prompt_tokens'] == 8192 and request['outputs'] == 32
        assert request['ids'] == comparison['expected'] and len(request['token_ns']) == 32
        assert stats['cached'] == 0 and stats['drafted'] == 0 and not stats['drafts']
        assert all(a < b for a, b in zip(request['token_ns'], request['token_ns'][1:]))
        row = {'arm': label, 'trial': trial, 'warmup': marker['warmup'], 'prompt_tokens': 8192, 'outputs': 32,
               'single_load_s': loaded['load_ns'] / 1e9,
               'prefill_to_sample_s': request['prefill_to_sample_ns'] / 1e9,
               'prefill_to_sample_tps': request['prefill_to_sample_tps'],
               'inter_output_s': request['inter_output_ns'] / 1e9,
               'inter_output_tps': request['inter_output_tps'],
               'request_wall_s': request['wall_ns'] / 1e9, 'trial_wall_s': data['wall_ns'] / 1e9,
               'upstream_prefill_s_rounded': stats['prefill_s'], 'upstream_decode_s_rounded': stats['decode_s'],
               'upstream_rounds': stats['rounds'], 'cached_tokens': stats['cached'],
               'output_sha256_i32_le': hashlib.sha256(b''.join(i.to_bytes(4, 'little') for i in request['ids'])).hexdigest()}
        measurements.append(row)
        trials.append(row)
    assert len(rows) == 14
    metrics = {}
    for key in ['prefill_to_sample_s', 'prefill_to_sample_tps', 'inter_output_s', 'inter_output_tps', 'request_wall_s', 'trial_wall_s']:
        values = [row[key] for row in trials if not row['warmup']]
        metrics[key] = {'samples': values, 'median': statistics.median(values), 'min': min(values), 'max': max(values)}
    arms[label] = {'loaded': loaded, 'metrics': metrics}
for mode in ['debug', 'asan', 'release']:
    receipt = json.loads((raw / 'tensorfold-path-build-r1' / mode / 'result.json').read_text())
    assert receipt['exit_code'] == receipt['container_exit_code'] == 0 and receipt['container_removed']
post = json.loads((proof / 'postflight-final.json').read_text())
assert post['lease_free'] and post['reference_preserved'] and all(x['absent'] for x in post['owned_identities'])
observations = [json.loads(line) for path in proof.glob('*/observations.jsonl') for line in path.read_text().splitlines()]
assert observations and all(not x['violations'] for x in observations)
thermal = {'gpu_peak_c': max(x['gpu_c'] for x in observations),
           'platform_peak_c': max(t['value_c'] for x in observations for t in x['temperatures'] if t['name'] == 'acpitz'),
           'minimum_mem_available_bytes': min(x['available_bytes'] for x in observations)}
result = {'scope': window['scope'], 'source_capsule': window['source_capsule'],
          'executable_sha256': window['executable_sha256'], 'prompt_sha256_i32_le': window['prompt_sha256_i32_le'],
          'arms': arms, 'measurements': measurements, 'thermal': thermal,
          'c_entry_vs_direct_median_percent': {key: 100 * (arms['c17-embedded']['metrics'][key]['median'] / arms['python-direct']['metrics'][key]['median'] - 1)
                                             for key in ['prefill_to_sample_tps', 'inter_output_tps']},
          'limitations': ['Complete upstream delegation; not autonomous C17 numerical execution',
                         '8K C1 repetitive physical prompt only; no long-context/concurrency/general-quality claim',
                         'Serial arms, uncontrolled filesystem/GPU warming; observed ranges are not confidence intervals',
                         'Timing starts inside the binding; excludes C prompt-list transfer and outer JSON/output handling',
                         'No MTP/vision request; MTP weights/state remain allocated at depth6',
                         'Vision constructor disabled; original reference server enables vision',
                         'Process-lifetime interpreter/daemon; no production HTTP/reactive retirement qualification']}
(here / 'measurements.json').write_text(json.dumps(result, indent=2) + '\n')
with (here / 'measurements.csv').open('w', newline='') as output:
    writer = csv.DictWriter(output, fieldnames=list(measurements[0]))
    writer.writeheader()
    writer.writerows(measurements)
(here / 'verification.json').write_text(json.dumps({'postflight': post, 'window_exit_code': window['exit_code'],
    'retained_initial_window_exit_code': json.loads((raw / 'tensorfold-path-model-r1/result.json').read_text())['exit_code'],
    'output_ids_equal': True, 'complete_sequences': 12, 'collection_verified_files': len(collection),
    'thermal': thermal, 'baseline_only': True}, indent=2) + '\n')
print(json.dumps({'arms': {label: arm['metrics'] for label, arm in arms.items()}, 'thermal': thermal,
                  'difference_percent': result['c_entry_vs_direct_median_percent']}))
