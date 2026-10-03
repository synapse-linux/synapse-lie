#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild the 128K complete-path report without running inference."""
from pathlib import Path
import csv
import hashlib
import json
import math

here = Path(__file__).resolve().parent
root = here.parents[3]
raw = root / 'evidence/tensorfold-fan-collected-r1'
proof = raw / 'tensorfold-path-long-r2'
collection = json.loads((proof / 'collection-final-manifest.json').read_text())
for name, digest in collection.items():
    assert hashlib.sha256((raw / name).read_bytes()).hexdigest() == digest, name
window = json.loads((proof / 'result.json').read_text())
assert window['exit_code'] == 0 and window['restored'] and not window['errors']
assert window['thermal_profile'] == 'fan-controller-firmware-margin-v1'
comparison = json.loads((proof / 'comparison-131072.json').read_text())
assert comparison['output_ids_equal'] and comparison['previous_owned_ids_equal']
assert len(comparison['expected']) == 32
measurements, arms, telemetry = [], {}, []
for label in ['python-direct', 'c17-embedded']:
    rows = [json.loads(line) for line in (proof / (label + '.jsonl')).read_text().splitlines()]
    assert len(rows) == 4
    loaded, marker, data, complete = rows
    assert loaded['event'] == 'loaded' and loaded['schema'] == 'synapse-lie.tensorfold-path.v1'
    assert loaded['source_pin'] == '191188075bca56a7c71074a79375eb4c1cb22e1c'
    assert loaded['recipe_pin'] == 'c506d4c1498a32be7f8f9bd5555a2105caea9c10'
    assert loaded['context'] == 262144 and loaded['slots'] == 5 and loaded['kv'] == 'int8'
    assert loaded['prefill_rows'] == 2048 and not loaded['graphs'] and len(loaded['patches']) == 8
    assert marker == {'event': 'trial_begin', 'trial': 0, 'warmup': False, 'mode': label}
    assert data['event'] == 'trial' and data['concurrency'] == 1 and not data['draft']
    assert data['temperature'] == 0 and data['top_k'] == 20 and data['top_p'] == .95 and data['seed'] == 1234
    assert complete == {'event': 'complete', 'exit_code': 0} and len(data['requests']) == 1
    request = data['requests'][0]
    stats = request['upstream_stats']
    assert request['prompt_tokens'] == 131072 and request['outputs'] == 32
    assert request['ids'] == comparison['expected'] and len(request['token_ns']) == 32
    assert stats['cached'] == 0 and stats['drafted'] == 0 and not stats['drafts'] and stats['rounds'] == 31
    assert all(a < b for a, b in zip(request['token_ns'], request['token_ns'][1:]))
    assert request['prefill_to_sample_ns'] == request['token_ns'][0]
    assert request['inter_output_ns'] == request['token_ns'][-1] - request['token_ns'][0]
    assert math.isclose(request['prefill_to_sample_tps'], 131072e9 / request['prefill_to_sample_ns'])
    assert math.isclose(request['inter_output_tps'], 31e9 / request['inter_output_ns'])
    row = {'arm': label, 'trial': 0, 'warmup': False, 'prompt_tokens': 131072, 'outputs': 32,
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
    observations = [json.loads(line) for line in (proof / label / 'observations.jsonl').read_text().splitlines()]
    assert observations and all(not x['violations'] for x in observations)
    for observation in observations:
        assert observation['thermal_policy'] == window['thermal_profile']
        fan = observation['fan']
        assert 0 <= fan['level'] <= 12 and fan['maximum'] == 12
        assert fan['full_speed'] == (fan['level'] == 12)
        assert observation['telemetry_interval_s'] == (.5 if fan['full_speed'] else 1.0)
        assert observation['gpu_thermal_margin_c'] > 5
        telemetry.append({'arm': label, 'elapsed_s': (observation['time_ns'] - observations[0]['time_ns']) / 1e9,
                          'gpu_c': observation['gpu_c'],
                          'acpi_max_c': max(x['value_c'] for x in observation['temperatures'] if x['name'] == 'acpitz'),
                          'fan_level': fan['level'], 'fan_hottest_c': fan['hottest_c'],
                          'gpu_margin_c': observation['gpu_thermal_margin_c'],
                          'mem_available_bytes': observation['available_bytes']})
    receipt = json.loads((proof / label / 'result.json').read_text())
    assert receipt['exit_code'] == receipt['container_exit_code'] == 0 and receipt['container_removed']
    arms[label] = {'loaded': loaded, 'measurement': row, 'request': request,
                   'thermal': {'samples': len(observations),
                               'full_speed_samples': sum(x['fan']['full_speed'] for x in observations),
                               'gpu_peak_c': max(x['gpu_c'] for x in observations),
                               'platform_peak_c': max(t['value_c'] for x in observations for t in x['temperatures'] if t['name'] == 'acpitz'),
                               'minimum_gpu_headroom_c': min(x['gpu_thermal_margin_c'] for x in observations),
                               'minimum_mem_available_bytes': min(x['available_bytes'] for x in observations)}}
for mode in ['debug', 'asan', 'release']:
    directory = raw / 'tensorfold-fan-build-r1' / mode
    receipt = json.loads((directory / 'result.json').read_text())
    assert receipt['exit_code'] == receipt['container_exit_code'] == 0 and receipt['container_removed']
    assert '100% tests passed, 0 tests failed out of 3' in (directory / 'command.log').read_text()
post = json.loads((proof / 'postflight-final.json').read_text())
assert post['lease_free'] and post['reference_preserved'] and post['collector_absent']
assert all(x['absent'] for x in post['owned_identities'])
assert all(x['unchanged'] for x in post['capsules'])
old = raw / 'tensorfold-path-long-r1'
old_window = json.loads((old / 'result.json').read_text())
old_receipt = json.loads((old / 'python-direct/result.json').read_text())
old_rows = [json.loads(line) for line in (old / 'python-direct.jsonl').read_text().splitlines()]
assert old_window['exit_code'] == old_receipt['exit_code'] == 125
assert old_receipt['container_exit_code'] == 0 and old_window['restored']
assert old_rows[-1]['event'] == 'complete' and old_rows[-1]['exit_code'] == 0
assert old_rows[2]['requests'][0]['outputs'] == 32
thermal = {'gpu_peak_c': max(x['gpu_c'] for x in telemetry),
           'platform_peak_c': max(x['acpi_max_c'] for x in telemetry),
           'minimum_gpu_headroom_c': min(x['gpu_margin_c'] for x in telemetry),
           'minimum_mem_available_bytes': min(x['mem_available_bytes'] for x in telemetry),
           'full_speed_samples': sum(x['fan_level'] == 12 for x in telemetry), 'samples': len(telemetry)}
result = {'scope': window['scope'], 'source_capsule': window['source_capsule'],
          'executable_sha256': window['executable_sha256'], 'prompt_sha256_i32_le': window['prompt_sha256_i32_le'],
          'arms': arms, 'measurements': measurements, 'thermal': thermal,
          'c_entry_vs_direct_single_observation_percent': {key: 100 * (measurements[1][key] / measurements[0][key] - 1)
                                                         for key in ['prefill_to_sample_tps', 'inter_output_tps']},
          'limitations': ['Complete upstream delegation; not autonomous C17 numerical execution',
                         'One 128K C1 repetitive physical prompt per arm; no repeated-performance/general-quality claim',
                         'No request warmup; upstream warms kernels at startup; serial arms have uncontrolled JIT/filesystem warming',
                         'Timing starts inside the binding; excludes C prompt-list transfer and outer JSON/output handling',
                         'No MTP/vision request; MTP weights/state allocated at depth6; vision constructor disabled',
                         'One upstream GPU owner; SSD reader up to64 participating threads, not measured total thread count',
                         'Process-lifetime interpreter/daemon; no production HTTP/reactive retirement qualification']}
(here / 'measurements.json').write_text(json.dumps(result, indent=2) + '\n')
for filename, rows in [('measurements.csv', measurements), ('telemetry.csv', telemetry)]:
    with (here / filename).open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
verification = {'postflight': post, 'window_exit_code': window['exit_code'],
                'retained_old_policy_window_exit_code': old_window['exit_code'],
                'retained_old_policy_supervisor_exit_code': old_receipt['exit_code'],
                'retained_old_policy_model_exit_code': old_receipt['container_exit_code'],
                'retained_old_policy_completed_outputs': 32, 'retained_old_policy_excluded': True,
                'output_ids_equal': True, 'previous_owned_ids_equal': True, 'complete_sequences': 2,
                'collection_verified_files': len(collection), 'thermal': thermal, 'baseline_only': True}
(here / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
print(json.dumps({'measurements': measurements, 'thermal': thermal,
                  'difference_percent': result['c_entry_vs_direct_single_observation_percent']}))
