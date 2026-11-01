# SPDX-License-Identifier: MIT
"""CPU-only regression of the already frozen PP/AR admission rule."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
source = H / 'publish-result.py'
spec = importlib.util.spec_from_file_location('R702_publisher_policy_only', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def value(pp, pp_a, pp_b, ar, ar_a, ar_b):
    return ({'PP': {'delta_percent': pp}, 'AR': {'delta_percent': ar}},
            {'PP': {'a': pp_a, 'b': pp_b}, 'AR': {'a': ar_a, 'b': ar_b}})

cases = [
    ('tiny positive retained without a gain floor', (1e-12, 1e-12, 1e-12, 0, 0, 0), True, False, True),
    ('positive PP and both AR losses hold normal delivery', (.2, .1, .3, -.01, -.001, -.02), True, True, False),
    ('even tiny repeatable AR loss holds normal delivery', (.2, .1, .3, -1e-12, -1e-12, -1e-12), True, True, False),
    ('opposing PP orders stay mixed', (.1, -.1, .3, 0, 0, 0), False, False, False),
    ('one tied PP order does not establish both-positive', (.1, 0, .2, 0, 0, 0), False, False, False),
    ('all PP losses remain negative', (-.2, -.1, -.3, 0, 0, 0), False, False, False),
    ('opposing AR orders are retained rather than vetoed', (.2, .1, .3, -.01, -.1, .08), True, False, True),
    ('exact ties do not manufacture PP gain', (0, 0, 0, 0, 0, 0), False, False, False),
]
checked = []
for name, values, pp_keep, ar_hold, ready in cases:
    aggregate, pairs = value(*values)
    saved = copy.deepcopy((aggregate, pairs))
    result = module.decision(aggregate, pairs)
    assert result['retain_PP_positive'] is pp_keep
    assert result['AR_guard_negative_both_orders'] is ar_hold
    assert result['retain_for_normal_delivery'] is ready
    assert result['normal_artifact_promoted'] is False
    assert result['minimum_gain_threshold'] is None
    assert result['post_hoc_context_selector'] is False
    assert result['all_signed_samples_retained'] is True
    assert (aggregate, pairs) == saved
    checked.append(name)
assert module.decision(*value(-.2, -.1, -.3, 0, 0, 0))['state'] == 'FULL_CONTEXT_MODEL_PP_NEGATIVE'
assert module.decision(*value(.1, -.1, .3, 0, 0, 0))['state'] == 'FULL_CONTEXT_MODEL_PP_MIXED'
bad = []
for name, invalid in [('nan', float('nan')), ('positive infinity', float('inf')),
                      ('negative infinity', -float('inf')), ('boolean', True),
                      ('text', '0.1')]:
    a, p = value(.1, .1, .1, 0, 0, 0)
    a['PP']['delta_percent'] = invalid
    try:
        module.decision(a, p)
    except ValueError:
        bad.append(name)
    else:
        raise AssertionError('Invalid numeric delta accepted: ' + name)
for name in ['missing phase', 'missing order', 'extra order']:
    a, p = value(.1, .1, .1, 0, 0, 0)
    if name == 'missing phase':
        a.pop('AR')
    elif name == 'missing order':
        p['PP'].pop('b')
    else:
        p['AR']['unexpected'] = 1
    try:
        module.decision(a, p)
    except ValueError:
        bad.append(name)
    else:
        raise AssertionError('Incomplete/extra comparison accepted: ' + name)
assert not (H / 'result.json').exists(), 'Preparation must not publish active model results'
out = dict(passed=True, CPU_only=True, GPU_used=False, new_model_requests=0,
    actual_R702_qualification=False, tested_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    frozen_protocol='Retain positive PP only with both orders positive; hold normal delivery when aggregate AR loses in both orders',
    checked_cases=checked, invalid_inputs_rejected=bad,
    minimum_gain_floor=None, actual_model_result_published=False)
(H / 'postprocessing-decision-checks.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out, indent=2))
