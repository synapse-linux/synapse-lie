# SPDX-License-Identifier: MIT
"""Account for every reached prefill kernel before choosing another variant."""
from collections import Counter
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
collection = read(H / 'collection.json')
assert collection['read_only'] and collection['actual_exit_code'] == 0
assert not collection['workload_started_or_restarted']
old = E / 'r727-selected-phase-intake'
verification = read(old / 'verification.json')
assert verification['passed'] and verification['intake_sha256'] == sha(old / 'intake.json')
old_intake = read(old / 'intake.json')
helper = E / 'r606-selected-sustained-profile/stage-helpers.py'
assert sha(helper) == old_intake['family_rule_sha256']
spec = importlib.util.spec_from_file_location('retained_rules', helper)
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)
aliases = old_intake['role_normalizations']


def validate(q):
    assert q['actual_prefill_chunks'] == 128
    assert set(q['prefill_counts']) == set(q['prefill_durations_ns'])
    assert all(type(v) is int and v > 0 for v in q['prefill_counts'].values())
    assert all(type(v) is int and v > 0 for v in q['prefill_durations_ns'].values())
    assert sum(q['prefill_durations_ns'].values()) == q['prefill_kernel_ns']
    for name in q['prefill_counts']:
        rules.family(aliases.get(name, name))


profiles = []
families = []
kernels = []
for item in collection['records']:
    path = H / item['derived_name']
    assert sha(path) == item['derived_sha256']
    q = read(path)
    validate(q)
    profiles.append(q)
    times, counts = Counter(), Counter()
    arm = 'candidate' if q['candidate'] else 'control'
    for name, ns in q['prefill_durations_ns'].items():
        family = rules.family(aliases.get(name, name))
        times[family] += ns
        counts[family] += q['prefill_counts'][name]
        kernels.append(dict(arm=arm, family=family, name=name, total_ns=ns,
                            calls=q['prefill_counts'][name],
                            ms_per_chunk=ns / 128e6,
                            share_percent=100 * ns / q['prefill_kernel_ns']))
    assert sum(times.values()) == q['prefill_kernel_ns']
    assert sum(counts.values()) == sum(q['prefill_counts'].values())
    for name, ns in times.most_common():
        families.append(dict(arm=arm, family=name, total_ns=ns, calls=counts[name],
                             calls_per_chunk=counts[name] / 128,
                             ms_per_chunk=ns / 128e6,
                             share_percent=100 * ns / q['prefill_kernel_ns']))
control, = [q for q in profiles if not q['candidate']]
candidate, = [q for q in profiles if q['candidate']]
assert control['prefill_counts'] == candidate['prefill_counts']
assert len(control['prefill_counts']) == 57
pair = read(E / 'r758-q8-cu-normal-model256k/profile-pair-live.json')
delta = {name: candidate['prefill_durations_ns'][name] - value
         for name, value in control['prefill_durations_ns'].items()}
assert delta == pair['profile_ledger']['phase_ledgers']['prefill']['kernel_delta_ns']
assert sum(delta.values()) == candidate['prefill_kernel_ns'] - control['prefill_kernel_ns']

# Deliberate corruptions must fail the independent accounting checks.
refused = []
first = next(iter(control['prefill_counts']))
for defect in ('chunk_divisor', 'missing_count', 'zero_count', 'float_count',
               'negative_time', 'wrong_sum', 'unknown_family'):
    bad = copy.deepcopy(control)
    if defect == 'chunk_divisor': bad['actual_prefill_chunks'] = 127
    if defect == 'missing_count': del bad['prefill_counts'][first]
    if defect == 'zero_count': bad['prefill_counts'][first] = 0
    if defect == 'float_count': bad['prefill_counts'][first] = 1.5
    if defect == 'negative_time': bad['prefill_durations_ns'][first] = -1
    if defect == 'wrong_sum': bad['prefill_kernel_ns'] += 1
    if defect == 'unknown_family':
        bad['prefill_counts']['deliberately unknown reached kernel'] = bad['prefill_counts'].pop(first)
        bad['prefill_durations_ns']['deliberately unknown reached kernel'] = bad['prefill_durations_ns'].pop(first)
    try:
        validate(bad)
    except (AssertionError, ValueError):
        refused.append(defect)
    else:
        raise AssertionError('Corrupt accounting accepted: ' + defect)
assert len(refused) == 7

# Shape-derived source requests, not DRAM bytes, cache misses or occupancy.
stage_budgets = []
for bk in (256, 160, 128):
    bm, bn, k, rows, m, threads = 64, 32, 10240, 2048, 320, 256
    assert k % bk == 0 and bk % 32 == 0
    cpr = bk // 8
    ai, bi = (bm * cpr + 255) // 256, (bn * cpr + 255) // 256
    ctas, stages = (m // bm) * (rows // bn), k // bk
    requests = (ai + bi) * threads * 16 * stages * ctas
    valid = (bm + bn) * bk * 2 * stages * ctas
    assert valid == 629145600 and requests >= valid
    stage_budgets.append(dict(BK=bk, stages=stages, barriers_per_CTA=1 + 2 * stages,
        LDS_bytes=(bm + bn) * (bk + 8) * 2, prefetch_vector_slots_per_thread=ai + bi,
        logical_source_operand_bytes=requests, valid_source_operand_bytes=valid,
        redundant_clamped_source_bytes=requests - valid,
        original_K16_updates=k // 16, chain0_updates=k // 32, chain1_updates=k // 32))
assert stage_budgets[1]['logical_source_operand_bytes'] == 671088640

out = dict(schema='lie.current-prefill-costs.v1', passed=True,
    read_only=True, GPU_work_started=False, diagnostic_profile=True,
    provisional_until_R758_final_review=True, model_throughput_measured=False,
    source_plan_sha256=collection['plan_sha256'], collection_sha256=sha(H / 'collection.json'),
    source_cases=[{k: v for k, v in x.items() if k != 'utf8'} for x in collection['records']],
    family_rule_sha256=sha(helper), role_normalizations=aliases,
    complete_kernel_names_per_arm=57, complete_kernel_calls_per_arm=sum(control['prefill_counts'].values()),
    unknown_names=0, unknown_duration_ns=0, negative_controls=refused,
    families=families, kernels=sorted(kernels, key=lambda x: (x['arm'], -x['total_ns'])),
    complete_signed_kernel_delta_ns=sum(delta.values()), signed_closure_residual_ns=0,
    HC_down_stage_source_budgets=stage_budgets,
    HC_down_unique_operand_bytes=320 * 10240 * 2 + 2048 * 10240 * 2 + 2048 * 320 * 6,
    physical_bandwidth_or_occupancy_measured=False, bandwidth_ceiling_claimed=False,
    normal_selected='R718', MTP_paused=True, future_grant=False)
(H / 'analysis.json').write_text(json.dumps(out, indent=2) + '\n')
for label, rows in [('families', families), ('kernels', out['kernels'])]:
    with (H / (label + '.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
print(json.dumps(dict(passed=True, unknown_duration_ns=0, names_per_arm=57,
                     refused_controls=len(refused), control_families=[x for x in families if x['arm']=='control'],
                     HC_down_stage_source_budgets=stage_budgets)))
