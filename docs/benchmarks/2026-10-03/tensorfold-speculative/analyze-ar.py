#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify full-length AR controls against the original speculative campaign."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

here = Path(__file__).resolve().parent
root = here.parents[3]
raw = root / 'evidence/tensorfold-ar-collected-r1'
proof = raw / 'tensorfold-ar-controls-r1'
original_raw = root / 'evidence/tensorfold-drafts-collected-r1'
original = original_raw / 'tensorfold-drafts-model-r2'
for base, directory in [(raw, proof), (original_raw, original)]:
    collection = json.loads((directory / 'collection-final-manifest.json').read_text())
    for name, digest in collection.items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == digest, name
window = json.loads((proof / 'result.json').read_text())
original_window = json.loads((original / 'result.json').read_text())
for record in [window, original_window]:
    assert record['exit_code'] == 0 and record['gpu_free'] and record['reference_stopped'] and not record['errors']
for key in ['source_capsule', 'executable_sha256', 'environment', 'long_prompt_sha256_i32_le']:
    assert window[key] == original_window[key], key
comparison = json.loads((proof / 'comparison.json').read_text())
measurements, summaries = [], {}
for workload, repetitions, warmups in [('prose', 5, 1), ('128k', 1, 0)]:
    assert comparison[workload]['mtp_full_256_ids_equal'] and len(comparison[workload]['expected']) == 256
    name = workload + '-c17-embedded'
    grouped = {}
    for mode, directory in [('ar', proof), ('speculative', original)]:
        rows = [json.loads(line) for line in (directory / (name + '.jsonl')).read_text().splitlines()]
        assert len(rows) == 2 + 2 * (repetitions + warmups) and rows[-1] == {'event': 'complete', 'exit_code': 0}
        loaded = rows[0]
        assert loaded['context'] == 262144 and loaded['slots'] == 5 and loaded['depth'] == 6
        assert loaded['kv'] == 'int8' and loaded['prefill_rows'] == 2048 and not loaded['graphs']
        assert loaded['source_pin'] == '191188075bca56a7c71074a79375eb4c1cb22e1c'
        receipt = json.loads((directory / name / 'result.json').read_text())
        assert receipt['exit_code'] == receipt['container_exit_code'] == 0 and receipt['container_removed']
        trials = []
        for trial in range(repetitions + warmups):
            marker, data = rows[1 + 2 * trial:3 + 2 * trial]
            assert marker['event'] == 'trial_begin' and marker['warmup'] == (trial < warmups)
            assert data['draft'] == (mode == 'speculative') and data['concurrency'] == 1
            assert data['temperature'] == (1 if workload == 'prose' else 0) and data['seed'] == 1234
            assert data['top_p'] == .95 and data['top_k'] == 20
            request = data['requests'][0]
            stats = request['upstream_stats']
            assert request['ids'] == comparison[workload]['expected'] and request['outputs'] == 256
            assert request['prompt_tokens'] == (64 if workload == 'prose' else 131072)
            assert stats['cached'] == 0 and stats['drafts'] == (mode == 'speculative')
            if mode == 'ar':
                assert stats['drafted'] == stats['accepted'] == 0 and stats['rounds'] == 255
            assert math.isclose(request['inter_output_tps'], 255e9 / request['inter_output_ns'])
            row = {'workload': workload, 'entry': 'c17-embedded', 'mode': mode, 'trial': trial,
                   'warmup': marker['warmup'], 'prompt_tokens': request['prompt_tokens'], 'outputs': 256,
                   'single_load_s': loaded['load_ns'] / 1e9,
                   'prefill_to_sample_s': request['prefill_to_sample_ns'] / 1e9,
                   'prefill_to_sample_tps': request['prefill_to_sample_tps'],
                   'inter_output_s': request['inter_output_ns'] / 1e9,
                   'inter_output_tps': request['inter_output_tps'], 'request_wall_s': request['wall_ns'] / 1e9,
                   'rounds': stats['rounds'], 'drafted': stats['drafted'], 'accepted': stats['accepted'],
                   'output_sha256_i32_le': hashlib.sha256(b''.join(i.to_bytes(4, 'little') for i in request['ids'])).hexdigest()}
            trials.append(row)
            measurements.append(row)
        grouped[mode] = {key: {'samples': [r[key] for r in trials if not r['warmup']],
                              'median': statistics.median(r[key] for r in trials if not r['warmup'])}
                         for key in ['prefill_to_sample_s', 'prefill_to_sample_tps', 'inter_output_s', 'inter_output_tps', 'request_wall_s']}
    summaries[workload] = {'kind': 'median-of-five' if repetitions == 5 else 'single-observation',
                           'modes': grouped,
                           'speculative_vs_ar_observed_percent': {key: 100 * (grouped['speculative'][key]['median'] / grouped['ar'][key]['median'] - 1)
                                                                  for key in ['prefill_to_sample_tps', 'inter_output_tps']}}
post = json.loads((proof / 'postflight-final.json').read_text())
assert post['lease_free'] and post['reference_preserved'] and post['collector_absent'] and post['gpu_free']
assert not post['reference_running'] and all(x['absent'] for x in post['owned_identities'])
assert post['original_speculative_records_verified'] == 61
observations = [json.loads(line) for path in proof.glob('*/observations.jsonl') for line in path.read_text().splitlines()]
assert observations and all(not x['violations'] for x in observations)
thermal = {'gpu_peak_c': max(x['gpu_c'] for x in observations),
           'platform_peak_c': max(t['value_c'] for x in observations for t in x['temperatures'] if t['name'] == 'acpitz'),
           'minimum_gpu_headroom_c': min(x['gpu_thermal_margin_c'] for x in observations),
           'minimum_mem_available_bytes': min(x['available_bytes'] for x in observations)}
result = {'scope': window['scope'], 'summaries': summaries, 'measurements': measurements,
          'full_256_ids_equal_in_both_workloads': True, 'postflight': post, 'thermal': thermal,
          'limitations': ['Same engine/source/settings/prompt/seed/256-output cap; modes occupy separate serial windows',
                         'Five prose samples after one warmup; one predictable128K observation per mode',
                         'Observed mode contrast is not an isolated MTP-vs-prompt-lookup or thermal/clock attribution',
                         'Original upstream delegation, not native C17 MTP/reactive execution or published prose-headline parity']}
(here / 'ar-controls.json').write_text(json.dumps(result, indent=2) + '\n')
with (here / 'ar-controls.csv').open('w', newline='') as output:
    writer = csv.DictWriter(output, fieldnames=list(measurements[0]))
    writer.writeheader()
    writer.writerows(measurements)
print(json.dumps({'summaries': summaries, 'thermal': thermal, 'all_full_256_ids_equal': True}))
