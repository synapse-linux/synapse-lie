# SPDX-License-Identifier: MIT
"""Independently recompute the retained cost tables, with corruption controls."""
import base64
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

H = Path(__file__).resolve().parent
R = H.parents[2]
Q = H.parent / 'r628-ssm-lds-layout-normal8k'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


p = read(Q / 'window-plan.json')
root = Q / p['label']
saved = read(root / 'independent-review.json')
helper = H.parent / 'r606-selected-sustained-profile/stage-helpers.py'
assert sha(helper) == read(helper.parent / 'window-plan.json')['staged_sha256']['stage-helpers.py']
spec = importlib.util.spec_from_file_location('retained_rules_independent_replay', helper)
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)
expected = {}
for profile in saved['profiles']:
    file = root / profile['path']
    assert sha(file) == profile['sha256']
    with file.open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r['Start_Timestamp']))
    phase = None
    chunks = decodes = 0
    times, counts, family_times, family_calls = Counter(), Counter(), Counter(), Counter()
    samples, geometry = defaultdict(list), defaultdict(Counter)
    spans, seen = [], set()
    for row in rows:
        key = row['Agent_Id'], row['Dispatch_Id']
        assert key not in seen
        seen.add(key)
        if '::EmbedKernel(' in row['Kernel_Name']:
            n = int(row['Grid_Size_X'])
            if n == 2048 * 256:
                assert phase != 'decode'
                phase = 'prefill'
                chunks += 1
            else:
                assert n == 256 and chunks == 4
                phase = 'decode'
                decodes += 1
        if phase != 'prefill':
            continue
        start, end = int(row['Start_Timestamp']), int(row['End_Timestamp'])
        assert start < end
        duration = end - start
        name = row['Kernel_Name']
        family = rules.family(p['native_ssm_kernel'] if name == p['candidate_ssm_kernel'] else name)
        times[name] += duration
        counts[name] += 1
        family_times[family] += duration
        family_calls[family] += 1
        samples[name].append(duration)
        geometry[name][tuple(int(row[k]) for k in ('Workgroup_Size_X', 'Workgroup_Size_Y',
            'Workgroup_Size_Z', 'Grid_Size_X', 'Grid_Size_Y', 'Grid_Size_Z', 'VGPR_Count',
            'SGPR_Count', 'LDS_Block_Size', 'Scratch_Size'))] += 1
        spans.append((start, end))
    assert chunks == 4 and decodes == 1 and len(times) == 55
    assert dict(times) == profile['prefill_durations_ns']
    assert dict(counts) == profile['prefill_counts']
    union = 0
    left, right = spans[0]
    for start, end in spans[1:]:
        if start <= right:
            right = max(right, end)
        else:
            union += right - left
            left, right = start, end
    union += right - left
    total = sum(times.values())
    span = max(e for _, e in spans) - min(s for s, _ in spans)
    ledger = dict(kernel_ns=total, union_ns=union, span_ns=span,
        gap_ns=span - union, overlap_ns=total - union)
    assert ledger == profile['prefill']
    expected['candidate' if profile['candidate'] else 'control'] = dict(
        times=times, counts=counts, family_times=family_times, family_calls=family_calls,
        samples=samples, geometry=geometry, phase_totals=ledger, path=str(file.relative_to(R)), sha256=sha(file))


def verify(c):
    assert c['passed'] and not c['GPU_used'] and not c['new_model_inference'] and not c['new_kernel']
    assert not c['normal_default_changed'] and c['diagnostic_times_are_not_PP_TG']
    assert not c['physical_bandwidth_measured'] and not c['occupancy_measured']
    assert not c['all_other_module_runtime_capture_claimed']
    assert c['source']['plan_sha256'] == sha(Q / 'window-plan.json')
    assert c['source']['selected_binary_sha256'] == p['candidate_binary_sha256']
    assert c['source']['selected_build'] == 'build/q2-ssm-lds-layout-normal-r627'
    assert len(c['traces']) == 2 and {x['arm'] for x in c['traces']} == set(expected)
    assert len(c['kernels']) == 110 and len(c['families']) == 26
    for arm, truth in expected.items():
        trace, = [x for x in c['traces'] if x['arm'] == arm]
        assert trace['path'] == truth['path'] and trace['sha256'] == truth['sha256']
        assert trace['prefill_chunks'] == 4 and trace['reached_kernel_names'] == 55
        assert trace['one_diagnostic_decode_step_excluded'] and trace['unclassified_ns'] == 0
        assert trace['phase_totals'] == truth['phase_totals']
        assert not trace['performance_timing'] and trace['hardware_busy_percent'] is None
        actual = [x for x in c['kernels'] if x['arm'] == arm]
        assert len(actual) == 55 and {x['name'] for x in actual} == set(truth['times'])
        for row in actual:
            name = row['name']
            duration, count = truth['times'][name], truth['counts'][name]
            family = rules.family(p['native_ssm_kernel'] if name == p['candidate_ssm_kernel'] else name)
            assert row['family'] == family
            assert row['ms_per_2048_chunk'] == duration / 4e6
            assert row['calls_per_chunk'] == count / 4
            assert row['share_percent'] == duration / truth['phase_totals']['kernel_ns'] * 100
            assert row['mean_ms'] == duration / count / 1e6
            assert row['p95_ms'] == sorted(truth['samples'][name])[math.ceil(.95 * count) - 1] / 1e6
            assert {tuple(x['values']): x['calls'] for x in row['observed_resource_geometries']} == truth['geometry'][name]
        actual_families = [x for x in c['families'] if x['arm'] == arm]
        assert len(actual_families) == 13 and {x['family'] for x in actual_families} == set(truth['family_times'])
        for row in actual_families:
            family = row['family']
            assert row['ms_per_2048_chunk'] == truth['family_times'][family] / 4e6
            assert row['dispatches_per_chunk'] == truth['family_calls'][family] / 4
            assert row['share_percent'] == truth['family_times'][family] / truth['phase_totals']['kernel_ns'] * 100
        assert math.isclose(sum(x['share_percent'] for x in actual_families), 100, abs_tol=1e-10)


c = read(H / 'costs.json')
verify(c)
mutations = {
    'wrong_kernel_duration': lambda x: x['kernels'][0].update(ms_per_2048_chunk=0),
    'wrong_chunk_divisor': lambda x: x['traces'][0].update(prefill_chunks=3),
    'unknown_family': lambda x: x['kernels'][0].update(family='Other'),
    'dropped_kernel': lambda x: x['kernels'].pop(),
    'wrong_call_count': lambda x: x['kernels'][0].update(calls_per_chunk=1),
    'wrong_phase_total': lambda x: x['traces'][0]['phase_totals'].update(kernel_ns=1),
    'unsupported_bandwidth_claim': lambda x: x.update(physical_bandwidth_measured=True),
    'unsupported_full_capture_claim': lambda x: x.update(all_other_module_runtime_capture_claimed=True),
    'stale_binary': lambda x: x['source'].update(selected_binary_sha256='0' * 64),
}
for name, mutate in mutations.items():
    bad = deepcopy(c)
    mutate(bad)
    try:
        verify(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError('Corrupted intake accepted: ' + name)
try:
    rules.family('deliberately unknown reached kernel')
except ValueError:
    pass
else:
    raise AssertionError('Unknown reached kernel accepted')
for name, rows in [('families.csv', c['families']), ('kernels.csv', c['kernels'])]:
    with (H / name).open() as f:
        actual = list(csv.DictReader(f))
    assert actual == [{key: str(value) for key, value in row.items()
        if key != 'observed_resource_geometries'} for row in rows]
a = read(H / 'q2-current.json')
assert a['passed'] and not a['GPU_used'] and not a['runtime_Q2_module_capture']
assert a['user_argument_count'] == 12 and a['metadata']['.kernarg_segment_size'] == 96
assert a['ISA']['full_function_byte_coverage'] and a['ISA']['instruction_packets'] == 2641
assert a['ISA']['instructions']['s_barrier'] == 8
assert a['metadata']['.vgpr_count'] == a['descriptor_reserved_VGPR'] == 96
assert a['static_LDS_bytes'] == 18560 and a['profiled_LDS_allocation_bytes'] == 18944
assert sha(R / a['module']) == a['module_sha256']
assert sha(H / 'q2-current.isa.txt') == a['disassembly_sha256']
assert a['source_sha256'] == {name: sha(R / name) for name in a['source_sha256']}
for name, log_key, result_key in [('initial-name-decoder-failure.json', 'actual_log', 'actual_result'),
        ('initial-Q2-resource-reader-failure.json', 'log', 'thermal_result')]:
    failure = read(H / name)
    raw = base64.b64decode(failure['source_base64'])
    assert hashlib.sha256(raw).hexdigest() == failure['source_sha256']
    assert failure['actual_exit_code'] == 1
    log = Path(failure[log_key])
    result = Path(failure[result_key])
    log = log if log.is_absolute() or log.exists() else H / log
    result = result if result.is_absolute() or result.exists() else H / result
    assert 'AssertionError' in log.read_text() and read(result)['child_exit_code'] == 1
for folder in ('corrected-CPU-thermal', 'Q2-audit-corrected-CPU-thermal', 'publication-CPU-thermal'):
    result = read(H / folder / 'result.json')
    assert result['exit_code'] == result['child_exit_code'] == 0 and result['reason'] is None
receipt_path = R / 'docs/development/validation/qwen-selected-kernel-costs-r629-2026-10-30.json'
receipt = read(receipt_path)
recheck = read(H / 'r628-publication-recheck.json')
assert recheck['passed'] and recheck['actual_normal_model_delivery_verified']
assert recheck['actual_collected_hashes'] == 148 and recheck['all4_contexts_and24samples_verified']
for key in ('artifacts_sha256', 'history_sources_sha256'):
    for name, want in receipt[key].items():
        assert sha(R / name) == want, name
assert sha(R / receipt['report']) == receipt['report_sha256']
state = read(H.parent / 'CURRENT.json')
assert state['r629']['receipt_sha256'] == sha(receipt_path)
assert state['selected_build'] == 'build/q2-ssm-lds-layout-normal-r627'
assert state['latest_release']['label'] == p['label']
assert state['active_gpu_window'] is None and state['active_runtime'] is None
links = 0
for name in (R / receipt['report'], R / 'README.md', R / 'docs/PROGRESS.md'):
    text = name.read_text()
    if name.name == 'PROGRESS.md':
        text = text.split('\n## ', 1)[0]
    for target in re.findall(r'\]\(([^)]+)\)', text):
        if '://' in target or target.startswith('#'):
            continue
        resolved = (name.parent / target.split('#')[0]).resolve()
        if resolved != H / 'verification.json':
            assert resolved.exists(), (name, target)
        links += 1
out = dict(passed=True, GPU_used=False, new_model_inference=False, reached_names_per_arm=55,
    families_per_arm=13, kernel_rows=110, all_counts_durations_geometries_and_phase_totals_reproduced=True,
    unknown_family_rejected=True, corruption_controls_rejected=list(mutations),
    original_two_CPU_failures_preserved=True, links_checked=links,
    latest_normal_GPU_result_R628_reverified=True,
    source_R628_plan_sha256=sha(Q / 'window-plan.json'),
    selected_build_unchanged=True, latest_release_unchanged=True, future_grant=False)
(H / 'verification.json').write_text(json.dumps(out, indent=2) + '\n')
assert (H / 'verification.json').is_file()
print(json.dumps(out))
