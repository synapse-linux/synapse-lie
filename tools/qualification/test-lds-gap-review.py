# SPDX-License-Identifier: MIT
"""Reject false persistence qualification, including aggregate-valid collapse."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location('gap_review', Path(__file__).with_name('review-lds-gap.py'))
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)
profiles = {}
for case in review.CASES:
    ratio = 0.0 if case.endswith('contiguous') else 96.0
    profiles[case] = {'values': {'LDSBankConflict': [ratio]*10,
        'SQ_WAVES_sum': [512.0]*10, 'SQC_LDS_IDX_ACTIVE': [100.0]*10,
        'SQC_LDS_BANK_CONFLICT': [ratio]*10},
        'active_nonzero_instances': [20]*10, 'single_identical_slot': [False]*10,
        'between_rep4_and_rep5_ms': 205 if case.startswith('gap-') else 2}
assert review.persistence(profiles)['counter_persistence_qualified']
rejected = []
for label in ('no-gap','baseline-gap','negative-gap','wrong-waves','ratio-corrupt',
              'collapsed-identical','lost-instance','unstable-ratio','single-ratio-drift',
              'no-separation'):
    p = copy.deepcopy(profiles)
    t = p['gap-contiguous']
    if label == 'no-gap': t['between_rep4_and_rep5_ms'] = 10
    if label == 'baseline-gap': p['pmc-contiguous']['between_rep4_and_rep5_ms'] = 210
    if label == 'negative-gap': p['pmc-contiguous']['between_rep4_and_rep5_ms'] = -1
    if label == 'wrong-waves': t['values']['SQ_WAVES_sum'][7] = 511
    if label == 'ratio-corrupt': t['values']['LDSBankConflict'][7] = 100
    if label == 'collapsed-identical':
        for i in range(5,10):
            t['values']['LDSBankConflict'][i] = 100
            t['values']['SQC_LDS_BANK_CONFLICT'][i] = 100
            t['active_nonzero_instances'][i] = 1
            t['single_identical_slot'][i] = True
    if label == 'lost-instance': t['active_nonzero_instances'][7] = 19
    if label == 'unstable-ratio':
        t['values']['LDSBankConflict'][5:] = [2]*5
        t['values']['SQC_LDS_BANK_CONFLICT'][5:] = [2]*5
    if label == 'single-ratio-drift':
        t['values']['LDSBankConflict'][7] = 2
        t['values']['SQC_LDS_BANK_CONFLICT'][7] = 2
    if label == 'no-separation':
        for key in ('pmc-conflict','gap-conflict'):
            p[key]['values']['LDSBankConflict'] = [0]*10
            p[key]['values']['SQC_LDS_BANK_CONFLICT'] = [0]*10
    assert not review.persistence(p)['counter_persistence_qualified'], label
    rejected.append(label)
out = {'passed': True, 'negative_controls': rejected, 'GPU_used': False}
Path(sys.argv[1]).write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out))
