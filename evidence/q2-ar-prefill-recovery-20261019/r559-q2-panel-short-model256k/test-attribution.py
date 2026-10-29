# SPDX-License-Identifier: MIT
"""Qualify reporting against closed R555 and rejecting CSV controls, CPU only."""
import copy
import importlib.util
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('new_attribution', H/'attribute-result.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
assert all(os.environ.get(k) == '-1' for k in ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
negative = []


def reject(label, action):
    try:
        action()
    except (AssertionError, ValueError, TypeError, KeyError, IndexError):
        negative.append(label)
    else:
        raise AssertionError('Accepted '+label)


fields = a.prior.FIELDS


def row(i, name, gx=256):
    return dict(zip(fields, ['1', str(i), name, str(i*1000), str(i*1000+100),
        str(gx), '1', '1', '256', '1', '1']))


rows = [row(1, '__amd_rocclr_fillBufferAligned'),
        row(2, 'lie::qwen_hip::token_ops::EmbedKernel(', 2048*256),
        row(3, '(anonymous namespace)::IndexerQueryFloatCarry4Score('),
        row(4, 'lie::qwen_hip::token_ops::EmbedKernel(', 256),
        row(5, 'lie::qwen_hip::planar::Q8PlanarVocabularyKernel(')]
initial, chunks, decode = a.prior.split(rows, 2048)
assert len(initial) == 1 and len(chunks) == 1 and len(decode) == 2
alias = 'void lie::qwen_hip::f16_projection::(anonymous namespace)::AttentionFixedShapeKernel<256, 128, 2, 8, 1, 1, false, false, true, false, false, false, false, false>(...)'
assert a.classify(alias, 256) == 'Q8-stored attention projections'
assert a.classify(rows[2]['Kernel_Name'], 256) == 'Indexer score and mark'
assert a.classify('(anonymous namespace)::Q2WeightPanelPackKernel(...)', 256) == 'Q2 original-byte panel preparation'
reject('unknown symbol', lambda: a.classify('unknown_unqualified_kernel', 256))
reject('unqualified wider score alias', lambda: a.classify('(anonymous namespace)::IndexerQueryFloatCarry8Score(', 256))
reject('fixed alias wrong tile', lambda: a.classify(alias.replace('<256,', '<128,'), 256))
reject('fixed alias wrong role', lambda: a.classify(alias.replace('false, false, true,', 'true, false, true,'), 256))
reject('fixed alias missing argument', lambda: a.classify(alias.replace('false, false>(...)', 'false>(...)'), 256))
reject('empty CSV', lambda: a.prior.split([], 2048))
reject('wrong depth', lambda: a.prior.split(rows, 4096))
reject('non-frontier depth', lambda: a.prior.split(rows, 2049))
for key, value in [('Dispatch_Id', '2'), ('Start_Timestamp', 'bad'),
                   ('End_Timestamp', '3000'), ('Kernel_Name', ''),
                   ('Grid_Size_X', '0'), ('Workgroup_Size_X', '-1')]:
    bad = copy.deepcopy(rows)
    bad[2][key] = value
    reject('invalid '+key, lambda: a.prior.split(bad, 2048))
bad = copy.deepcopy(rows)
del bad[2]['Agent_Id']
reject('missing CSV field', lambda: a.prior.split(bad, 2048))
reject('prefill after decode', lambda: a.prior.split(rows+[row(6, rows[1]['Kernel_Name'], 2048*256)], 2048))
reject('duplicate decode boundary', lambda: a.prior.split(rows+[row(6, rows[3]['Kernel_Name'])], 2048))

prior = H.parent/'r555-q2-panel-model256k'
plan = a.read(prior/'window-plan.json')
root = prior/plan['label']
verification = a.read(prior/'verification.json')
assert verification['passed'] and verification['external_passed']
assert a.sha(root/'strong-closure.json') == verification['strong_sha256']
strong = a.read(root/'strong-closure.json')
assert a.sha(root/'independent-review.json') == strong['artifact_hashes']['independent-review.json']
review = a.read(root/'independent-review.json')
proofs = []
for profile in review['profiles']:
    relative = Path(profile['path'])
    assert not relative.is_absolute() and '..' not in relative.parts
    path = root/relative
    assert a.sha(path) == profile['sha256'] == strong['artifact_hashes'][str(relative)]
    result = a.inspect_trace(path, profile)
    assert result['boundary']['chunks'] == 128
    assert all(x['kernel_ns']-x['overlap_ns']+x['gap_ns'] == x['span_ns'] for x in result['phases'])
    proofs.append(dict(trace_sha256=profile['sha256'], **result['boundary'],
        classified_families=len({x['family'] for x in result['families']}),
        all_frozen_phase_durations_and_call_counts_exact=True))
bad = dict(review['profiles'][0], sha256='0'*64)
reject('changed CSV bytes', lambda: a.inspect_trace(root/review['profiles'][0]['path'], bad))
frozen = a.read(H/'window-plan.json')
for group in ['source_sha256', 'source_dependencies_sha256']:
    for path, digest in frozen[group].items():
        assert a.sha(a.R/path) == digest, path
record = dict(passed=True, GPU_used=False, CPU_only=True, new_model_measurements=False,
    qualification_source='CLOSED_R555_SAVED_TRACES_NOT_R559_RESULTS',
    prior_strong_sha256=verification['strong_sha256'], prior_release_sha256=verification['release_sha256'],
    actual_closed_traces=proofs, refusal_controls=negative, unclassified_dispatches=0,
    R559_inputs_unchanged=True, source_sha256={path.name:a.sha(path) for path in [Path(__file__), H/'attribute-result.py', a.PRIOR]})
(H/'attribution-method-check.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(dict(passed=True, closed_traces=len(proofs), actual_frontiers=256,
    refusals=len(negative), R559_inputs_unchanged=True, GPU_used=False)))
