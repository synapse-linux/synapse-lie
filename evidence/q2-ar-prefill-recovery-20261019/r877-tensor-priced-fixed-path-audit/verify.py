# SPDX-License-Identifier: MIT
"""Independent sums over the saved byte ledger, CSV and original inventory."""
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
a = read(H / 'analysis.json')
assert a['passed'] and a['CPU_only'] and len(a['rejected_controls']) == 16
assert a['source_sha256'] == sha(H / 'analyze.py')
for name, expected in a['input_sha256'].items(): assert sha(R / name) == expected
csv_rows = list(csv.DictReader((H / 'priced-fixed-roles.csv').open()))
assert len(csv_rows) == len(a['roles']) == 10
by_role = {r['role']: r for r in csv_rows}; assert len(by_role) == 10
inventory = read(R / 'evidence/q2-ar-prefill-recovery-20261019/r1-current-profile/ar-weight-inventory.json')
tensors = {x['name']: x for x in inventory['tensors']}
seen = set(); q8_total = hc_total = cost_total = 0
for row in a['roles']:
    role = row['role']; c = by_role[role]
    assert int(c['actual_forwards']) == row['actual_forwards'] == 4
    assert int(c['actual_dispatches']) == row['actual_dispatches']
    assert len(row['original_tensor_names']) == int(c['original_matrices'])
    size = 0
    for name in row['original_tensor_names']:
        assert name not in seen; seen.add(name)
        t = tensors[name]; elements = t['shape'][0] * t['shape'][1]
        expected = elements * 2 if role.startswith('HC-') else elements * 34 // 32
        assert expected == t['logical_weight_bytes_per_matrix'] == t['span_bytes_including_padding']
        size += expected
    assert size == row['logical_weight_bytes_per_forward'] == int(c['logical_weight_bytes_per_forward'])
    assert Decimal(c['kernel_ms_per_forward']) * Decimal(4000000) == row['total_kernel_ns']
    assert abs(float(c['logical_weight_GB_s']) - size * 4 / row['total_kernel_ns']) < 1e-10
    if role.startswith('HC-'): hc_total += size
    else: q8_total += size
    cost_total += row['total_kernel_ns']
assert q8_total == a['all_Q8_bytes_per_forward'] == 3822796800
assert hc_total == a['HC_up_down_weight_bytes_per_forward'] == 1271398400
assert len(seen) == 327 + 97 + 97
assert cost_total == a['priced_kernel_ns']
assert sum(r['total_ns'] for r in a['unpriced']) == a['unpriced_kernel_ns']
assert cost_total + a['unpriced_kernel_ns'] == a['total_kernel_ns']
ar = R / 'evidence/q2-ar-prefill-recovery-20261019/r844-current-stage-and-HC-reuse-audit/AR-families.csv'
family_rows = list(csv.DictReader(ar.open()))
assert sum(int(x['total_kernel_ns']) for x in family_rows) == a['total_kernel_ns'] == 136496668
assert all(x['actual_forwards'] == '4' for x in family_rows)
assert a['DRAM_traffic_measured'] is a['independent_hardware_ceiling_measured'] is False
assert a['performance_limit_allowed'] is a['candidate_exclusion_allowed'] is False
temperature = read(H / 'analysis-thermal/result.json')
assert temperature['exit_code'] == temperature['child_exit_code'] == 0
assert max(temperature['peak_c'].values()) < 98
result = dict(passed=True, independent_integer_byte_and_duration_sums=True,
    actual_forward_divisor=4, original_Q8_matrices=327, original_HC_matrices=194,
    all_priced_weight_bytes_per_forward=q8_total + hc_total,
    profiled_priced_kernel_ms_per_forward=cost_total / 4e6,
    profiled_unpriced_kernel_ms_per_forward=a['unpriced_kernel_ns'] / 4e6,
    profiled_total_kernel_ms_per_forward=a['total_kernel_ns'] / 4e6,
    duration_closure_residual_ns=0, local_CPU_peak_C=max(temperature['peak_c'].values()),
    input_sha256={str(p.relative_to(R)): sha(p) for p in
        [H / 'analysis.json', H / 'analyze.py', H / 'priced-fixed-roles.csv', ar,
         H / 'analysis-exit.json', H / 'analysis-thermal/result.json']},
    verification_source_sha256=sha(Path(__file__)),
    fresh_model_or_GPU_work=False, fresh_model_throughput=False,
    physical_DRAM_or_bandwidth_ceiling_claim=False, candidate_exclusion=False,
    active_Mini_unchanged=True, R874_frozen_inputs_modified=False, future_grant=False)
with (H / 'verification.json').open('x') as f: json.dump(result, f, indent=2); f.write('\n')
print(json.dumps(result))
