# SPDX-License-Identifier: MIT
"""Record the qualified short envelope without inferring long-context admission."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


path = R / 'docs/development/validation/qwen-q2-panel-residency8k-result-2026-10-29.json'
d = read(path)
p = read(H / 'window-plan.json')
assert d['passed'] and d['artifact_hashes_verified'] == 390
assert d['comparisons']['baseline->resident-panel']['PP_positive_pairs'] == 6
assert d['comparisons']['resident-native->resident-panel']['PP_positive_pairs'] == 6
assert all(x['comparisons']['baseline->resident-panel']['PP_positive_pairs'] == 6 for x in d['points'])
d['short_context_component_and_private_model_benefit_retained'] = True
d['normal_delivery_decision'] = 'SHORT_2K_TO_8K_ENVELOPE_POSITIVE_NORMAL_POLICY_PENDING'
d['full256K_regression_cause_resolved'] = False
d['next'] = ('Retain the six-pair-positive2K..8K panel delivery;price a normal shared phase/context/resource '
             'and lifetime policy before automatic admission. The short resident-native delta does not '
             'resolve R555long-context causality. No unchanged full256K repeat or new precision/MTP axis.')
report = R / next(name for name in d['outputs'] if name.endswith('.md'))
report.write_text(report.read_text() + '''
## Decision

Preserve the positive2K..8Kdelivery:net whole-walk PP+0.885790%,all six pairs
favorable,and all four context cells favorable in all six pairs. At identical
resident footprint,consumer PP+1.001376%,all six pairs favorable. Baseline to
resident-native PP-0.114441% in this short scope. Its additional preparation,
module residency and allocation are part of that control;this is not a pure
DRAM-transaction measurement or a cause verdict for the full256K R555regression.

This closes the three-state diagnostic,not normal automatic selection. A shared
phase/context/resource and lifetime policy still needs explicit qualification;
do not fit an arbitrary cutoff to old winning cells or enable panels through256K
from this8Kscope. Keep the useful component and private caller. Normal R509/R520
remains selected;MTPstays paused. No new source algorithm is vetoed by magnitude.
''')
d['outputs'][str(report.relative_to(R))] = sha(report)
d['publication_sources_sha256'] = {str(f.relative_to(R)): sha(f) for f in [H / 'publish-result.py', Path(__file__)]}
path.write_text(json.dumps(d, indent=2) + '\n')

current_path = H.parent / 'CURRENT.json'
c = read(current_path)
release = dict(label=p['label'], plan_sha256=d['plan_sha256'], strong_sha256=d['strong_sha256'],
               release_sha256=d['release_sha256'], workload_passed=True,
               independent_retirement_verified=True, actual_launch_exit=0, external_passed=True,
               status=d['state'])
for key in ['latest_release', 'latest_remote_window']:
    c['previous_' + key + '_before_R557'] = c[key]
    c[key] = release
c['latest_actual_release'] = release
c['active_gpu_window'] = None
c['owned_gpu_work_remaining'] = False
c['latest_completed_block'] = 'R557 actual three-state diagnostic complete:24case/review/390hash/exactCPUreplay/strong-release/two external scans pass;short2K..8KnetPP+0.885790%,sixof6pairs;normalpolicy pending.'
c['current_work'] = c['latest_completed_block']
c['q2_panel_residency8k_method']['GPU_comparison_pending'] = False
c['q2_panel_residency8k_result'] = dict(record=str(path.relative_to(R)), sha256=sha(path),
    passed=True, net_PP_delta_percent=d['comparisons']['baseline->resident-panel']['PP_delta_percent'],
    positive_pairs=6, measured_envelope=[2048, 8192], normal_default_changed=False)
c['next'] = c['next_action'] = c['next_available_safe_action'] = d['next']
c['last_goal_turn_classification'] = dict(classification='progress',
    evidence='New original-model three-state data separates retained positive consumer/short-model benefit from small short-scope residency cost;all24cases/390hashes/exactreplay/retirement verified. No GPU work remains in R557.')
current_path.write_text(json.dumps(c, indent=2) + '\n')
print(json.dumps(dict(finalized=True, normal_default_changed=False, GPU_used=False, record=str(path))))
