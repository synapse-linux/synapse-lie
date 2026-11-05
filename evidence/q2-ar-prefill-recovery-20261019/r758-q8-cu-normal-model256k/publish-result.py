# SPDX-License-Identifier: MIT
"""Publish all actual model samples; independently total integer phase times."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
D = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_csv(name, rows):
    assert rows
    for target in (H / name, D / ('Q8-CU-NORMAL-MODEL256K-R758-' + name.upper())):
        with target.open('w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


p = read(H / 'window-plan.json')
r = H / p['label']
v = read(H / 'verification.json')
review = read(r / 'independent-review.json')
release = read(r / 'release.json')
driver = read(H / 'actual-window-driver-result.json')
replay = read(H / 'independent-exact-CPU-replay.json')
assert v['passed'] and v['external_passed'] and review['passed'] and replay['passed']
assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
assert v['strong_sha256'] == sha(r / 'strong-closure.json') == release['strong_closure_sha256']
assert v['release_sha256'] == sha(r / 'release.json')
assert review['actual_Q8_CU_mode_launches_verified'] and review['unchanged_other_dispatch_geometry_verified']
assert [x['actual_CU_mode_calls'] for x in review['profiles']] == [0, 48]
assert all(x['target_calls'] == 48 for x in review['profiles'])
assert not review['normal_default_changed'] and review['excluded_samples'] == 0

samples = []
for index, run in enumerate(review['runs'], 2):
    source = r / (str(index) + '-' + run['case'] + '.jsonl')
    raw = [json.loads(line) for line in source.read_text().splitlines()]
    assert raw[-1] == dict(event='complete', exit_code=0)
    points = [x for x in raw if x['event'] == 'walk_point']
    jobs = [x for x in raw if x['event'] == 'job']
    assert len(points) == len(jobs) == len(run['points']) == 128
    for saved, point, job in zip(run['points'], points, jobs, strict=True):
        assert point['prompt_tokens'] == saved['context']
        assert point['prefill_tokens'] == 2048 and point['output_tokens'] == 128
        assert job['prefill_chunk'] == 2048 and job['output_ids'] == saved['native_output_ids']
        assert len(job['output_ids']) == 128
        assert point['prefill_scope'] == 'core_sync_elapsed'
        for key in ('prefill_ns', 'decode_ns'):
            assert type(point[key]) is int and point[key] > 0 and point[key] == saved[key]
        row = dict(case=run['case'], arm='candidate' if run['candidate'] else 'control',
                   measured=run['performance_assessed'], context=saved['context'],
                   prefill_tokens=2048, output_tokens=128,
                   prefill_ns=point['prefill_ns'], decode_ns=point['decode_ns'],
                   PP_tps=2048e9 / point['prefill_ns'], AR_tps=128e9 / point['decode_ns'],
                   source=str(source.relative_to(ROOT)), source_sha256=sha(source))
        assert row['PP_tps'] == saved['pp_tps'] == point['prefill_tps']
        assert row['AR_tps'] == saved['tg_tps'] == point['decode_tps']
        samples.append(row)
assert len(samples) == 768 and sum(x['measured'] for x in samples) == 512


def rate(rows, phase):
    time_key, tokens = ('prefill_ns', 2048) if phase == 'PP' else ('decode_ns', 128)
    return len(rows) * tokens * 1e9 / sum(x[time_key] for x in rows)


def compare(rows):
    arms = {arm: [x for x in rows if x['arm'] == arm] for arm in ('control', 'candidate')}
    assert len(arms['control']) == len(arms['candidate']) > 0
    return {phase: dict(control_tps=rate(arms['control'], phase),
                        candidate_tps=rate(arms['candidate'], phase),
                        delta_percent=(rate(arms['candidate'], phase) / rate(arms['control'], phase) - 1) * 100)
            for phase in ('PP', 'AR')}


measured = [x for x in samples if x['measured']]
aggregate = compare(measured)
per_context = []
orders = []
for point in review['points']:
    context = point['context']
    actual = compare([x for x in measured if x['context'] == context])
    for phase in ('PP', 'AR'):
        assert actual[phase]['control_tps'] == point['control'][phase]
        assert actual[phase]['candidate_tps'] == point['candidate'][phase]
        assert actual[phase]['delta_percent'] == point[phase + '_delta_percent']
    per_context.append(dict(context=context, **actual))
    for pair, order in (('a', 'AB'), ('b', 'BA')):
        cell = compare([x for x in measured if x['context'] == context and x['case'].endswith('-' + pair)])
        orders.append(dict(context=context, order=order,
                           PP_delta_percent=cell['PP']['delta_percent'], AR_delta_percent=cell['AR']['delta_percent']))
whole_orders = {order: compare([x for x in measured if x['case'].endswith('-' + pair)])
                for pair, order in (('a', 'AB'), ('b', 'BA'))}
ar_orders=[x['AR']['delta_percent'] for x in whole_orders.values()]
if aggregate['AR']['delta_percent'] > 0 and all(x > 0 for x in ar_orders):
    decision='POSITIVE_AR_NORMAL_FULL_CONTEXT_ADMISSION_READY'
    next_step='Retain the small positive without a gain floor. Complete the normal-artifact admission receipt using all guards and context/order evidence; no fitted selector, deployment or implied achievement of the broader targets.'
elif aggregate['AR']['delta_percent'] < 0 and all(x < 0 for x in ar_orders):
    decision='NEGATIVE_AR_NORMAL_FULL_CONTEXT_RETAIN_POSITIVE_COMPONENT'
    next_step='Keep normalR718; retain the positive component and R745/R746 scoped observations. Explain the measured model/operator difference before any unchanged retry; no fitted context selector.'
else:
    decision='MIXED_AR_NORMAL_FULL_CONTEXT_RETAIN_ALL_ORDER_EVIDENCE'
    next_step='Retain all signed model/component/context/order observations. Resolve the measured order or operand confound before normal admission; no unchanged retry or fitted selector.'
assert len(review['points'])==128
assert [x['depth'] for x in review['profile_ledgers']]==[262144]

profiles = review['profiles']
target_delta = profiles[1]['target_ns'] - profiles[0]['target_ns']
ledger_rows = []
for phase, ledger in review['profile_ledgers'][0]['phase_ledgers'].items():
    assert ledger['closure_residual_ns'] == 0
    assert sum(ledger['kernel_delta_ns'].values()) == ledger['interval_deltas_ns']['kernel_ns']
    for name, delta in ledger['kernel_delta_ns'].items():
        ledger_rows.append(dict(phase=phase, kernel=name, candidate_minus_control_ns=delta))
target_rows = []
for profile in profiles:
    rows = list(csv.DictReader((r / profile['path']).open()))
    rows = sorted((x for x in rows if x['Kernel_Name'] in (p['native_kernel'], p['candidate_kernel'])),
                  key=lambda x: int(x['Start_Timestamp']))
    assert len(rows) == 48
    for i, x in enumerate(rows):
        target_rows.append(dict(arm='candidate' if profile['candidate'] else 'control', ordinal=i,
                               kernel=x['Kernel_Name'], rows=int(x['Grid_Size_X']) // 64,
                               start_ns=int(x['Start_Timestamp']), end_ns=int(x['End_Timestamp']),
                               duration_ns=int(x['End_Timestamp']) - int(x['Start_Timestamp'])))
    assert sum(x['duration_ns'] for x in target_rows[-48:]) == profile['target_ns']

observations = [row for path in r.glob('case-*.observations.json') for row in read(path)]
cpu = max(row['sensors']['k10temp/temp1_input'] / 1000 for row in observations)
gpu = max(row['sensors']['amdgpu/temp1_input'] / 1000 for row in observations)
assert cpu < 100
result = dict(passed=True, decision=decision,
              actual_original_model_test=True, selected_normal_build='build/attention-tagged-normal-r718',
              normal_default_changed=False, shared_C17_model_entry_verified=True,
              same_binary_OFF_ON=False, diagnostic_environment=None, normal_automatic_path=True,
              actual_CU_calls_OFF_ON=[0, 48], actual_target_calls_per_profile=48,
              prefill_dispatch_unchanged=True, unchanged_other_dispatch_geometry_verified=True,
              aggregate=aggregate, per_context=per_context, whole_curve_orders=whole_orders,
              context_orders=orders, all768_unprofiled_samples_retained=True, measured_frontiers=512,
              predeclared_warmup_frontiers=256, diagnostic_frontiers=2,
              all_full128_output_streams_identical=True, excluded_samples=0,
              minimum_gain_threshold=None, post_hoc_context_fitting=False,
              isolated_component_positive_retained=True, full_context_tested=True,
              quality_assessed=False, MTP_optimization_paused=True,
              profile_target_control_ns=profiles[0]['target_ns'], profile_target_candidate_ns=profiles[1]['target_ns'],
              profile_target_delta_ns=target_delta,
              profile_other_decode_kernel_delta_ns=review['profile_ledgers'][0]['phase_ledgers']['decode']['interval_deltas_ns']['kernel_ns']-target_delta,
              complete_signed_profile_ledgers=review['profile_ledgers'][0]['phase_ledgers'],
              achieved_bandwidth_or_hardware_cause_proven=False,
              CPU_peak_C=cpu, GPU_peak_C=gpu, driver_elapsed_s=driver['elapsed_s'],
              artifact_hashes_verified=v['artifact_hashes_verified'], exact_CPU_replay=True,
              integer_time_publication_verified=True, external_retirement_passed=True,
              plan_sha256=sha(H/'window-plan.json'), strong_sha256=v['strong_sha256'],
              release_sha256=v['release_sha256'], released_at=release['released_at'],
              leases=[], ports=[], lease_policy=p['lease_policy'], owned_GPU_work_remaining=False,
              future_grant=False, goal_complete=False,
              next=next_step)
(H/'result.json').write_text(json.dumps(result, indent=2)+'\n')
(ROOT/'docs/development/validation/qwen-q8-cu-normal-model256k-r758-2026-11-05.json').write_bytes((H/'result.json').read_bytes())
for name, rows in (('samples.csv', samples), ('orders.csv', orders), ('profile-kernels.csv', ledger_rows), ('profile-calls.csv', target_rows)):
    write_csv(name, rows)

table = '\n'.join(f"| {x['context']//1024}K | {x['PP']['control_tps']:.3f} | {x['PP']['candidate_tps']:.3f} | {x['PP']['delta_percent']:+.6f}% | {x['AR']['control_tps']:.4f} | {x['AR']['candidate_tps']:.4f} | {x['AR']['delta_percent']:+.6f}% |" for x in per_context)
pp, ar = aggregate['PP'], aggregate['AR']

# The report consumes the independently totalled result; it cannot relabel a
# negative or mixed test as positive. This occurs only after exact saved replay.
import runpy
runpy.run_path(str(H/'render-report.py'),run_name='__main__')
print(json.dumps(dict(passed=True,decision=decision,aggregate=aggregate,
    whole_curve_orders=whole_orders,samples=len(samples),integer_time_publication_verified=True)),flush=True)
