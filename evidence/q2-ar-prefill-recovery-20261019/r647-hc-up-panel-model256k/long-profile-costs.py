# SPDX-License-Identifier: MIT
"""Attribute saved full256K diagnostics; no new inference or throughput claim."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re

H = Path(__file__).resolve().parent
E = H.parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


data = read(H / 'long-profile-costs-input.json')
assert data['read_only'] and not data['GPU_used'] and data['new_model_requests'] == 0
early = read(H / 'profile-comparison-summary.json')
assert early['passed'] and data['completed_case_inputs_sha256'] == early['input_sha256']
plan = read(H / 'window-plan.json')
assert sha(H / 'window-plan.json') == 'e380f5e6d6d193a661ee2db3b4ad4fafc8ef54094a46592a92132c65ddd927f0'
helper = E / 'r606-selected-sustained-profile/stage-helpers.py'
helper_plan = read(helper.parent / 'window-plan.json')
assert sha(helper) == helper_plan['staged_sha256']['stage-helpers.py']
spec = importlib.util.spec_from_file_location('qualified_stage_rules', helper)
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)
ssm = read(E / 'r628-ssm-lds-layout-normal8k/window-plan.json')
remap={plan['candidate_hc_kernels'][k]:plan['native_hc_kernels'][k]for k in plan['native_hc_kernels']}
try:
    rules.family('deliberately unknown reached kernel')
except ValueError:
    pass
else:
    raise AssertionError('Unclassified kernel accepted')
records = []
collected_crosschecks = 0
for index, profile in enumerate(data['profiles']):
    assert profile['candidate'] is bool(index)
    assert profile['actual_prefill_chunks'] == 128 and profile['target_calls'] == 12032
    file = H / plan['label'] / (str(index) + '-' + plan['case_specs'][index]['name'] + '-case-review.json')
    if file.exists():
        assert sha(file) == early['input_sha256'][file.name]
        collected = read(file)
        assert all(collected[key] == value for key, value in profile.items())
        collected_crosschecks += 1
    targets = set(profile['target_durations_ns'])
    assert len(targets) == 2
    families = Counter()
    counts = Counter()
    kernels = []
    total = profile['prefill']['kernel_ns']
    for name, ns in profile['prefill_durations_ns'].items():
        normalized = remap.get(name,name)
        if normalized == ssm['candidate_ssm_kernel']:
            normalized = ssm['native_ssm_kernel']
        family = rules.family(normalized)
        assert type(ns) is int and ns > 0
        count = profile['prefill_counts'][name]
        assert type(count) is int and count > 0
        families[family] += ns
        counts[family] += count
        match = re.search(r'::(\w+)(?:<|\()', name)
        kernels.append(dict(kernel=match.group(1) if match else name,
                            full_name=name, total_ns=ns,
                            ms_per_2048_chunk=ns / 128e6,
                            share_percent=ns / total * 100, calls_per_chunk=count / 128))
    assert sum(families.values()) == total
    phase = profile['prefill']
    assert phase['kernel_ns'] - phase['overlap_ns'] + phase['gap_ns'] - phase['span_ns'] == 0
    records.append(dict(arm='candidate' if profile['candidate'] else 'control',
                        frontiers_averaged=128, reached_names=len(kernels), unclassified_ns=0,
                        kernel_ms_per_2048_chunk=total / 128e6,
                        all_signed_interval_totals=phase,
                        families=[dict(family=name, ms_per_2048_chunk=ns / 128e6,
                                       share_percent=ns / total * 100,
                                       calls_per_chunk=counts[name] / 128)
                                  for name, ns in families.most_common()],
                        kernels=sorted(kernels, key=lambda x: -x['total_ns'])))
result = dict(schema='lie.qwen.r647-completed-profile-cost-intake.v1', passed=True,
              GPU_used=False, new_model_requests=0, diagnostic_only=True,
              unprofiled_throughput_assessed=False,
              full_scope_verification_pending=collected_crosschecks != 2,
              collected_profile_proofs_exactly_crosschecked=collected_crosschecks,
              scope='Means across128 prefill chunks in the full256K diagnostic, not an isolated256K frontier or throughput',
              input_sha256=sha(H / 'long-profile-costs-input.json'),
              family_reader_sha256=sha(helper), analysis_source_sha256=sha(Path(__file__)),
              completed_case_inputs_sha256=data['completed_case_inputs_sha256'],
              profiles=records, bandwidth_measured=False, occupancy_measured=False,
              causal_explanation_established=False, normal_default_changed=False)
(H / 'long-profile-costs.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, scope=result['scope'],
                      profiles=[dict(arm=p['arm'], families=p['families'][:6],
                                     largest_kernels=[{k: v for k, v in row.items() if k != 'full_name'}
                                                      for row in p['kernels'][:7]])
                                for p in records])))
