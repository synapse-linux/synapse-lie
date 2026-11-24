# SPDX-License-Identifier: MIT
"""Audit the closed model scope and ordering; no new model or GPU request."""
import collections
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


p = read(H / 'window-plan.json')
r = H / p['label']
x = read(H / 'result.json')
v = read(H / 'verification.json')
strong, release = read(r / 'strong-closure.json'), read(r / 'release.json')
review = read(r / 'independent-review.json')
assert read(H / 'completion-r2-result.json')['passed']
assert read(H / 'publication-verification.json')['passed']
assert x['passed'] and v['passed'] and v['external_passed']
assert strong['passed'] and strong['independent_review_exit_code'] == 0
assert sha(H / 'window-plan.json') == x['plan_sha256'] == strong['plan_sha256']
assert sha(r / 'strong-closure.json') == x['strong_sha256'] == release['strong_closure_sha256']
assert sha(r / 'release.json') == x['release_sha256']
assert sha(r / 'independent-review.json') == strong['independent_review_sha256']
checked = []
for name, want in strong['artifact_hashes'].items():
    path = r / name
    if not path.exists():
        assert name in p['local_inputs'] and name in p['staged_sha256']
        path = R / p['local_inputs'][name]
        assert want == p['staged_sha256'][name]
    assert path.is_file() and path.suffix != '.gguf' and sha(path) == want, name
    checked.append(name)
assert len(checked) == v['artifact_hashes_verified'] == 147
external = read(H / 'external-check.json')
assert external['passed'] and external['receipts_match'] and external['boot_matches']
assert external['model_metadata_unchanged']
assert external['release_sha256'] == x['release_sha256']
assert len(external['scans']) == 2
for scan in external['scans']:
    assert not scan['owned_pids'] and not scan['kfd']
    assert all(not values for values in scan['groups'].values())

fields = ['Kernel_Name', 'Workgroup_Size_X', 'Workgroup_Size_Y', 'Workgroup_Size_Z',
          'Grid_Size_X', 'Grid_Size_Y', 'Grid_Size_Z', 'VGPR_Count', 'SGPR_Count',
          'LDS_Block_Size', 'Scratch_Size']
global_orders, queues, dispatch_orders = [], [], []
for profile in review['profiles']:
    rows = sorted(csv.DictReader((r / profile['path']).open()),
                  key=lambda row: (int(row['Start_Timestamp']), int(row['End_Timestamp'])))
    phase = 'preparation'
    order, per_queue, dispatch = [], collections.defaultdict(list), []
    for row in rows:
        if '::EmbedKernel(' in row['Kernel_Name']:
            n = int(row['Grid_Size_X']) // 256
            assert n in (1, 2048)
            phase = 'prefill' if n == 2048 else 'decode'
        if phase != 'prefill':
            continue
        item = tuple(row[key].replace(p['candidate_kernel'], p['native_kernel'])
                     if key == 'Kernel_Name' else row[key] for key in fields)
        order.append(item)
        dispatch.append((int(row['Dispatch_Id']), item))
        per_queue[(row['Queue_Id'], row['Stream_Id'])].append(item)
    global_orders.append(order)
    assert len({ident for ident, _ in dispatch}) == len(dispatch)
    dispatch_orders.append([item for _, item in sorted(dispatch)])
    queues.append(dict(per_queue))
counts_equal = collections.Counter(global_orders[0]) == collections.Counter(global_orders[1])
same_queue_keys = queues[0].keys() == queues[1].keys()
queue_results = []
for key in sorted(queues[0].keys() | queues[1].keys()):
    left, right = queues[0].get(key, []), queues[1].get(key, [])
    queue_results.append(dict(queue=key[0], stream=key[1], control_calls=len(left),
        candidate_calls=len(right), sequence_equal=left == right,
        counts_and_geometry_equal=collections.Counter(left) == collections.Counter(right)))
assert counts_equal, 'Published equal non-target count/geometry claim needs correction'

# The 8K domain was specified before R702 by R701; this is reconciliation,
# never a newly fitted context cutoff or a replacement for the full-curve rule.
runs = [row for row in review['runs'] if row['performance_assessed']]
short = {}
for phase, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
    rates = {}
    for candidate in [False, True]:
        points = [point for run in runs if run['candidate'] is candidate
                  for point in run['points'] if point['context'] <= 8192]
        assert len(points) == 8
        rates[candidate] = Fraction(len(points)*tokens*10**9, sum(point[key] for point in points))
    orders = {}
    for suffix in ['a', 'b']:
        times = {}
        for arm in ['control', 'candidate']:
            run = next(run for run in runs if run['case'] == arm+'-'+suffix)
            points = [point for point in run['points'] if point['context'] <= 8192]
            assert len(points) == 4
            times[arm] = sum(point[key] for point in points)
        orders[suffix] = float(100*(Fraction(times['control'], times['candidate'])-1))
    short[phase] = dict(control_tps=float(rates[False]), candidate_tps=float(rates[True]),
        delta_percent=float(100*(rates[True]/rates[False]-1)), order_delta_percent=orders)
out = dict(passed=True, CPU_only=True, GPU_used=False, new_model_requests=0,
    full_original_model_qualification_passed=True, artifact_hashes_independently_checked=len(checked),
    strong_sha256=x['strong_sha256'], release_sha256=x['release_sha256'],
    release_and_two_external_scans_verified=True,
    normalized_global_counts_geometry_and_resources_equal=counts_equal,
    normalized_global_chronological_order_equal=global_orders[0] == global_orders[1],
    normalized_dispatch_ID_order_equal=dispatch_orders[0] == dispatch_orders[1],
    chronological_mismatch_positions=sum(a != b for a, b in zip(*global_orders, strict=True)),
    queue_stream_keys_equal=same_queue_keys, per_queue_stream=queue_results,
    prior_8K_envelope_reconciliation=short, subcurve_used_for_selector_admission=False,
    full_curve_frozen_decision=x['decision'], normal_R654_unchanged=True,
    no_physical_cache_or_bandwidth_cause_proven=True, future_grant=False)
(H / 'closed-window-audit.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out))
