# SPDX-License-Identifier: MIT
"""Publish every matched three-state sample only after exact replay/release."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
MODES = ['baseline', 'resident-native', 'resident-panel']
EDGES = [('baseline', 'resident-native'), ('resident-native', 'resident-panel'), ('baseline', 'resident-panel')]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def aggregate(runs):
    points = [point for run in runs for point in run['points']]
    return dict(PP=len(points) * 2048e9 / sum(x['prefill_ns'] for x in points),
                AR=len(points) * 128e9 / sum(x['decode_ns'] for x in points),
                prefill_ns=sum(x['prefill_ns'] for x in points),
                decode_ns=sum(x['decode_ns'] for x in points),
                total_ns=sum(x['total_ns'] for x in points), frontiers=len(points))


p = read(H / 'window-plan.json')
r = H / p['label']
v = read(H / 'verification.json')
review = read(r / 'independent-review.json')
replay = read(H / 'independent-exact-CPU-replay.json')
external = read(H / 'external-check.json')
strong = read(r / 'strong-closure.json')
release = read(r / 'release.json')
assert v['passed'] and review['passed'] and replay['passed'] and external['passed']
assert replay['saved_review_exactly_reproduced'] and replay['saved_artifact_hashes_reverified_after_replay']
assert sha(H / 'window-plan.json') == sha(r / 'plan.json') == strong['plan_sha256'] == release['plan_sha256']
assert sha(r / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(r / 'release.json') == v['release_sha256'] == external['release_sha256']
assert len(external['scans']) == 2
assert all(not x['kfd'] and not x['owned_pids'] and not any(x['groups'].values()) for x in external['scans'])
for name, digest in strong['artifact_hashes'].items():
    source = R / p['local_inputs'][name] if name in ('qwen-control', 'qwen-candidate') else r / name
    assert sha(source) == digest, name
assert len(strong['commands']) == len(p['cases']) == 24
assert all(x['actual_exit_code'] == 0 for x in strong['commands'])
assert strong['independent_review_exit_code'] == 0
assert all(read(H / name / 'result.json')['exit_code'] == 0 for name in ['collection-thermal', 'replay-thermal'])
measured = [x for x in review['runs'] if x['performance_assessed']]
assert len(measured) == 18 and len(review['points']) == 4
states = {mode: aggregate([x for x in measured if x['mode'] == mode]) for mode in MODES}
comparisons = {}
for a, b in EDGES:
    samples = []
    for epoch in range(3):
        for suffix in ['a', 'b']:
            pair = [aggregate([next(x for x in measured if x['case'] == mode + '-e' + str(epoch) + '-' + suffix)])
                    for mode in (a, b)]
            samples.append(dict(epoch=epoch, suffix=suffix, control=pair[0], candidate=pair[1],
                                **{key + '_delta_percent': (pair[1][key] / pair[0][key] - 1) * 100
                                   for key in ['PP', 'AR']}))
    comparisons[a + '->' + b] = dict(
        **{key + '_delta_percent': (states[b][key] / states[a][key] - 1) * 100 for key in ['PP', 'AR']},
        PP_positive_pairs=sum(x['PP_delta_percent'] > 0 for x in samples), pairs=samples)

memory, peaks = [], {}
for i, name in enumerate(p['cases']):
    rows = read(r / ('case-' + str(i) + '-' + name + '.observations.json'))
    memory.append(dict(case=name, samples=len(rows), host_available_min_kib=min(x['memory_available_kib'] for x in rows)))
    for row in rows:
        for key, value in row['sensors'].items():
            if isinstance(value, int) and 'temp' in key:
                peaks[key] = max(peaks.get(key, value), value)

base = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
report = base / 'Q2-PANEL-RESIDENCY8K-R557.md'
curve = report.with_suffix('.csv')
samples = base / 'Q2-PANEL-RESIDENCY8K-R557-SAMPLES.csv'
with curve.open('w') as stream:
    fields = ['context', 'state', 'PP', 'AR', 'PP_min', 'PP_max', 'AR_min', 'AR_max']
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for i, point in enumerate(review['points']):
        for mode in MODES:
            values = [x['points'][i] for x in measured if x['mode'] == mode]
            assert len(values) == 6
            writer.writerow(dict(context=point['context'], state=mode, **point['states'][mode],
                                 PP_min=min(x['pp_tps'] for x in values), PP_max=max(x['pp_tps'] for x in values),
                                 AR_min=min(x['tg_tps'] for x in values), AR_max=max(x['tg_tps'] for x in values)))
with samples.open('w') as stream:
    timing = ['prefill_ns', 'decode_ns', 'total_ns', 'checkpoint_capture_ns', 'checkpoint_restore_ns', 'snapshot_payload_bytes']
    writer = csv.DictWriter(stream, fieldnames=['case', 'state', 'measured', 'warmup', 'context', 'PP', 'AR', *timing], lineterminator='\n')
    writer.writeheader()
    for run in review['runs']:
        for point in run['points']:
            writer.writerow(dict(case=run['case'], state=run['mode'], measured=run['performance_assessed'],
                                 warmup=run['predeclared_process_warmup'], context=point['context'],
                                 PP=point['pp_tps'], AR=point['tg_tps'], **{key: point[key] for key in timing}))

text = '''<!-- SPDX-License-Identifier: MIT -->
# Matched original-Q2 panel residency diagnostic — R557

All24commands, frozen review, complete collection, exact independent CPU replay
and external retirement pass. This diagnostic changes no normal default.
Same R556 executable and execution path, original read-only Qwen Q2 weights,
identical physical inputs, capacity262273/YaRN2, C1 AR/noMTP,
PP2048/chunk2048/TG128, RAM0/liveOFF/SSD0. Three separate8K/TG1 profiles precede
three full-process warmups and eighteen unprofiled walks, in three balanced
ABCCBA/CBAABC/ABCCBAcycles. Six measured samples per state; no sample excluded.
Every walk contains physical2K/4K/6K/8Kfrontiers. Full256K throughput is not
requalified by an8Kdiagnostic even though the full capacity reservation remains.

Baseline allocates no mirror; resident-native and resident-panel both prepare
the same48mirrors, charge15,854,469,120bytes and retain identical owner/loan
lifetimes. Only their prefill consumer selection differs. The original codes,
scales and arithmetic are preserved. Every physical prefix/full128-ID output
vector and the separate profile first tokens pass; no task-quality/full-logit
or F32-fidelity claim follows.

## Unprofiled results

| State | Equal-token PP | AR guard | Minimum run PP | Maximum run PP |
|---|---:|---:|---:|---:|
'''
for mode in MODES:
    values = [aggregate([x])['PP'] for x in measured if x['mode'] == mode]
    text += f"| {mode} | {states[mode]['PP']:.6f} | {states[mode]['AR']:.6f} | {min(values):.6f} | {max(values):.6f} |\n"
text += '\n| Edge | PP change | AR guard change | Positive complete-walk PP pairs |\n|---|---:|---:|---:|\n'
for key, value in comparisons.items():
    text += f"| {key} | {value['PP_delta_percent']:+.6f}% | {value['AR_delta_percent']:+.6f}% | {value['PP_positive_pairs']}/6 |\n"
text += '\nDecode dispatch is unchanged in all states; AR is an end-to-end guard.\n\n'
text += '| Context | Baseline PP | Resident-native PP | Resident-panel PP | Native-to-panel PP change | Positive pairs |\n|---:|---:|---:|---:|---:|---:|\n'
for point in review['points']:
    values = point['states']; edge = point['comparisons']['resident-native->resident-panel']
    text += f"| {point['context']} | {values['baseline']['PP']:.6f} | {values['resident-native']['PP']:.6f} | {values['resident-panel']['PP']:.6f} | {edge['PP_delta_percent']:+.6f}% | {edge['PP_positive_pairs']}/6 |\n"
text += '\n## All complete-walk samples\n\n| Run | State | Measured | PP | AR |\n|---|---|---|---:|---:|\n'
for run in review['runs']:
    value = aggregate([run])
    text += f"| {run['case']} | {run['mode']} | {run['performance_assessed']} | {value['PP']:.6f} | {value['AR']:.6f} |\n"
text += '\n## Separate diagnostic attribution\n\n| State | Pack calls | Pack ms | Down calls | Down ms | Prefill kernels ms | Prefill span ms |\n|---|---:|---:|---:|---:|---:|---:|\n'
for profile in review['profiles']:
    text += f"| {profile['mode']} | {profile['one_time_pack_calls']} | {profile['one_time_pack_ns']/1e6:.6f} | {profile['target_calls']} | {profile['target_ns']/1e6:.6f} | {profile['prefill']['kernel_ns']/1e6:.6f} | {profile['prefill']['span_ns']/1e6:.6f} |\n"
text += '\n| Edge | Down delta ms | Other kernels delta ms | Sum delta ms | Signed closure residual ns |\n|---|---:|---:|---:|---:|\n'
for ledger in review['profile_ledgers']:
    down = ledger['kernel_delta_ns']['Q2 down complete consumer']
    total = ledger['interval_deltas_ns']['kernel_ns']
    assert sum(ledger['kernel_delta_ns'].values()) == total and ledger['closure_residual_ns'] == 0
    text += f"| {ledger['control_mode']}->{ledger['candidate_mode']} | {down/1e6:+.6f} | {(total-down)/1e6:+.6f} | {total/1e6:+.6f} | 0 |\n"
text += '\nProfiles are sequential diagnostic observations, not repeated unprofiled speed or a hardware cause/ceiling. All other normalized dispatch counts/geometries match. Full selected loaded images pass; this does not inventory every device-memory object or establish exact device high-water.\n\n'
text += '## Charged load and preparation\n\n| Run | Load-to-ready ms | Preparation ms | Mirror bytes |\n|---|---:|---:|---:|\n'
for run in [*review['profiles'], *review['runs']]:
    policy = run['policy']; panel = policy['panel_preparation']
    text += f"| {run['case']} | {policy['load_to_ready_ns']/1e6:.6f} | {panel.get('preparation_ns',0)/1e6:.6f} | {panel.get('mirror_bytes',0)} |\n"
text += f"\n## Closure and limits\n\n{v['artifact_hashes_verified']} hashes verified; exact saved-review CPU replay,24case exits,independent review and two external owned-process/KFD scans pass. Strong `{v['strong_sha256']}`;release `{v['release_sha256']}` at `{release['released_at']}`. Plan `{sha(H/'window-plan.json')}`. Leases=[] under owner-waived-five-fds;no waived-lock operation claimed. Successful close is verified;real-device fault/retry remains separate. No own GPU work/waiter/reservation/futuregrant. Normal R509/R520 stays selected;MTPpaused.\n"
report.write_text(text)
result = dict(schema='synapse-lie.q2-panel-residency8k-result.v1', passed=True,
              state='COMPLETE_THREE_STATE_DIAGNOSTIC_NO_DEFAULT_CHANGE', plan_sha256=sha(H/'window-plan.json'),
              states=states, comparisons=comparisons, points=review['points'], profile_ledgers=review['profile_ledgers'],
              actual_cases=24, measured_frontiers=72, warmup_frontiers=12, diagnostic_frontiers=3,
              complete_physical_inputs_and_output_IDs_pass=True, new_precision_narrowing=False, new_quantization=False,
              normal_default_changed=False, full256K_performance_requalified=False, quality_assessed=False,
              sampled_memory=memory, temperature_peaks_mC=peaks, artifact_hashes_verified=v['artifact_hashes_verified'],
              strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'], release_at=release['released_at'],
              leases=[], lease_policy=p['lease_policy'], future_grant=False,
              outputs={str(x.relative_to(R)): sha(x) for x in [report, curve, samples]},
              next='Assess the three measured edges and sample spread before another implementation or full-context decision;retain the positive component,normalR509/R520 and MTPpause.')
path = R / 'docs/development/validation/qwen-q2-panel-residency8k-result-2026-10-29.json'
path.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, record=str(path), report=str(report), comparisons=comparisons, GPU_used=False)))
