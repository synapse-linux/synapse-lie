#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify and summarize unchanged imported speculative-engine observations."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

here = Path(__file__).resolve().parent
root = here.parents[3]
raw = root / 'evidence/tensorfold-drafts-collected-r1'
proof = raw / 'tensorfold-drafts-model-r2'
collection = json.loads((proof / 'collection-final-manifest.json').read_text())
for name, digest in collection.items():
    assert hashlib.sha256((raw / name).read_bytes()).hexdigest() == digest, name
window = json.loads((proof / 'result.json').read_text())
assert window['exit_code'] == 0 and not window['errors'] and window['reference_stopped'] and window['gpu_free']
assert window['reference_policy'] == 'test-only-no-automatic-restart'
assert window['environment']['TENSORFOLD_MTP_COPY'] == '1'
comparison = json.loads((proof / 'comparison.json').read_text())
assert comparison['128k']['qualified_ar_prefix_32_equal']
prompt = json.loads((proof / 'prose-prompt.json').read_text())
assert prompt['thinking'] and prompt['text'] == 'Explain why the sky is blue in a few paragraphs.'
measurements, arms = [], {}
for workload, repetitions, warmups, temperature in [('prose', 5, 1, 1), ('128k', 1, 0, 0)]:
    assert comparison[workload]['output_ids_equal']
    for entry in ['python-direct', 'c17-embedded']:
        name = workload + '-' + entry
        rows = [json.loads(line) for line in (proof / (name + '.jsonl')).read_text().splitlines()]
        assert len(rows) == 2 + 2 * (repetitions + warmups)
        loaded = rows[0]
        assert loaded['event'] == 'loaded' and loaded['schema'] == 'synapse-lie.tensorfold-path.v1'
        assert loaded['context'] == 262144 and loaded['slots'] == 5 and loaded['kv'] == 'int8'
        assert loaded['depth'] == 6 and loaded['confidence'] == .6 and not loaded['graphs']
        assert loaded['prefill_rows'] == 2048 and len(loaded['patches']) == 8
        assert loaded['source_pin'] == '191188075bca56a7c71074a79375eb4c1cb22e1c'
        assert loaded['recipe_pin'] == 'c506d4c1498a32be7f8f9bd5555a2105caea9c10'
        assert rows[-1] == {'event': 'complete', 'exit_code': 0}
        trials, requests = [], []
        for trial in range(repetitions + warmups):
            marker, data = rows[1 + 2 * trial:3 + 2 * trial]
            assert marker == {'event': 'trial_begin', 'trial': trial, 'warmup': trial < warmups, 'mode': entry}
            assert data['event'] == 'trial' and data['draft'] and data['concurrency'] == 1
            assert data['temperature'] == temperature and data['top_k'] == 20 and data['top_p'] == .95
            assert data['seed'] == 1234 and len(data['requests']) == 1
            request = data['requests'][0]
            stats = request['upstream_stats']
            assert request['prompt_tokens'] == (prompt['tokens'] if workload == 'prose' else 131072)
            assert request['ids'] == comparison[workload]['expected'] and request['outputs'] == len(request['ids'])
            assert 32 < request['outputs'] <= 256 and len(request['token_ns']) == request['outputs']
            assert stats['drafts'] and stats['cached'] == 0 and stats['drafted'] > 0 and stats['accepted'] > 0
            assert 0 < stats['rounds'] <= request['outputs'] - 1 and stats['accepted'] <= stats['drafted']
            assert all(a <= b for a, b in zip(request['token_ns'], request['token_ns'][1:]))
            assert request['prefill_to_sample_ns'] == request['token_ns'][0]
            assert request['inter_output_ns'] == request['token_ns'][-1] - request['token_ns'][0] > 0
            assert math.isclose(request['prefill_to_sample_tps'], request['prompt_tokens'] * 1e9 / request['prefill_to_sample_ns'])
            assert math.isclose(request['inter_output_tps'], (request['outputs'] - 1) * 1e9 / request['inter_output_ns'])
            row = {'workload': workload, 'entry': entry, 'trial': trial, 'warmup': trial < warmups,
                   'prompt_tokens': request['prompt_tokens'], 'outputs': request['outputs'],
                   'single_load_s': loaded['load_ns'] / 1e9,
                   'prefill_to_sample_s': request['prefill_to_sample_ns'] / 1e9,
                   'prefill_to_sample_tps': request['prefill_to_sample_tps'],
                   'inter_output_s': request['inter_output_ns'] / 1e9,
                   'inter_output_tps': request['inter_output_tps'],
                   'request_wall_s': request['wall_ns'] / 1e9, 'trial_wall_s': data['wall_ns'] / 1e9,
                   'upstream_prefill_s_rounded': stats['prefill_s'], 'upstream_decode_s_rounded': stats['decode_s'],
                   'rounds': stats['rounds'], 'drafted': stats['drafted'], 'accepted': stats['accepted'],
                   'acceptance_fraction': stats['accepted'] / stats['drafted'],
                   'outputs_after_first_per_round': (request['outputs'] - 1) / stats['rounds'],
                   'upstream_decode_ms_per_round_rounded': stats['decode_s'] * 1000 / stats['rounds'],
                   'cached_tokens': stats['cached'],
                   'output_sha256_i32_le': hashlib.sha256(b''.join(i.to_bytes(4, 'little') for i in request['ids'])).hexdigest()}
            measurements.append(row)
            trials.append(row)
            requests.append(request)
        metrics = {}
        for key in ['prefill_to_sample_s', 'prefill_to_sample_tps', 'inter_output_s', 'inter_output_tps',
                    'request_wall_s', 'trial_wall_s', 'outputs_after_first_per_round', 'acceptance_fraction']:
            values = [r[key] for r in trials if not r['warmup']]
            metrics[key] = {'samples': values, 'median': statistics.median(values), 'min': min(values), 'max': max(values)}
        receipt = json.loads((proof / name / 'result.json').read_text())
        assert receipt['exit_code'] == receipt['container_exit_code'] == 0 and receipt['container_removed']
        arms[name] = {'workload': workload, 'entry': entry, 'measured_repetitions': repetitions,
                      'summary_kind': 'median-of-five' if repetitions == 5 else 'single-observation',
                      'loaded': loaded, 'metrics': metrics, 'requests': requests}
for mode in ['debug', 'asan', 'release']:
    directory = raw / 'tensorfold-drafts-build-r1' / mode
    receipt = json.loads((directory / 'result.json').read_text())
    assert receipt['exit_code'] == receipt['container_exit_code'] == 0 and receipt['container_removed']
    log = (directory / 'command.log').read_text()
    assert '100% tests passed, 0 tests failed out of 3' in log
post = json.loads((proof / 'postflight-final.json').read_text())
assert post['lease_free'] and post['reference_preserved'] and post['collector_absent']
assert post['gpu_free'] and not post['reference_running']
assert all(x['absent'] for x in post['owned_identities']) and all(x['unchanged'] for x in post['capsules'])
observations = [json.loads(line) for name in arms for line in (proof / name / 'observations.jsonl').read_text().splitlines()]
assert observations and all(not x['violations'] for x in observations)
assert all(x['thermal_policy'] == 'fan-controller-firmware-margin-v1' for x in observations)
thermal = {'gpu_peak_c': max(x['gpu_c'] for x in observations),
           'platform_peak_c': max(t['value_c'] for x in observations for t in x['temperatures'] if t['name'] == 'acpitz'),
           'minimum_gpu_headroom_c': min(x['gpu_thermal_margin_c'] for x in observations),
           'minimum_mem_available_bytes': min(x['available_bytes'] for x in observations),
           'samples': len(observations), 'full_speed_samples': sum(x['fan']['full_speed'] for x in observations)}
failed = json.loads((raw / 'tensorfold-drafts-model-r1/result.json').read_text())
failed_prepare = json.loads((raw / 'tensorfold-drafts-model-r1/prepare/result.json').read_text())
assert failed['exit_code'] == 125 and not failed['arms'] and failed['reference_stopped'] and failed['gpu_free']
assert failed_prepare['exit_code'] == failed_prepare['container_exit_code'] == 1 and failed_prepare['container_removed']
result = {'scope': window['scope'], 'source_capsule': window['source_capsule'],
          'executable_sha256': window['executable_sha256'], 'prose_prompt': prompt,
          'long_prompt_sha256_i32_le': window['long_prompt_sha256_i32_le'],
          'arms': arms, 'measurements': measurements, 'thermal': thermal,
          'c_entry_vs_direct_percent': {workload: {key: 100 * (arms[workload + '-c17-embedded']['metrics'][key]['median'] /
                                                           arms[workload + '-python-direct']['metrics'][key]['median'] - 1)
                                                 for key in ['prefill_to_sample_tps', 'inter_output_tps']}
                                        for workload in ['prose', '128k']},
          'limitations': ['Delegated original Python/Torch/Triton engine, not autonomous C17 MTP/reactive execution',
                         'Prose uses recipe bench prompt, explicit seed1234, temperature1, thinking on; not a reproduction of unspecified published headline workload',
                         '128K is predictable counting input, greedy, one observation per entry; not long-context prose/general-quality qualification',
                         'MTP6/confidence0.6 and original prompt lookup both enabled; counters do not isolate their separate contribution',
                         'Same prompt repeats without a reused-prefix hit; JIT/filesystem/GPU warming are not controlled across serial entries',
                         'Internal timing excludes C prompt-list transfer and outer JSON/file handling',
                         'AR 128K campaign has only32 outputs and different thermal/order conditions; no matched causal speedup percentage',
                         'MTP/vision custom port belongs to the other fork; HTTP/cancellation/state/reactive integration remains open']}
(here / 'measurements.json').write_text(json.dumps(result, indent=2) + '\n')
with (here / 'measurements.csv').open('w', newline='') as output:
    writer = csv.DictWriter(output, fieldnames=list(measurements[0]))
    writer.writeheader()
    writer.writerows(measurements)
verification = {'window_exit_code': window['exit_code'], 'postflight': post, 'thermal': thermal,
                'complete_sequences': len(measurements), 'output_ids_equal': True,
                'qualified_128k_ar_prefix_32_equal': True, 'all_cached_tokens_zero': True,
                'collection_verified_files': len(collection), 'initial_prepare_window_exit_code': 125,
                'initial_prepare_child_exit_code': 1, 'initial_prepare_model_arms': 0,
                'custom_native_mtp_implemented': False}
(here / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
print(json.dumps({'arms': {name: {'metrics': arm['metrics'], 'summary_kind': arm['summary_kind']} for name, arm in arms.items()},
                  'thermal': thermal, 'difference_percent': result['c_entry_vs_direct_percent']}))
