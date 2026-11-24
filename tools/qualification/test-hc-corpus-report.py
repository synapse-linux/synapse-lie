# SPDX-License-Identifier: MIT
"""Replay qualified full curves and reject malformed publication inputs on CPU."""
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile

R = Path(__file__).resolve().parents[2]
assert all(os.environ.get(k) == '-1' for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
s = importlib.util.spec_from_file_location('hc_report', Path(__file__).with_name('hc-corpus-report.py'))
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
read = lambda p: json.loads(Path(p).read_text())
refusals = []
def reject(name, fn):
    try: fn()
    except (AssertionError,KeyError,ValueError,IndexError): refusals.append(name)
    else: raise AssertionError('Accepted ' + name)

oracles = []
for experiment, receipt in [
    ('r505-hc-moe-matched-model8k','qwen-hc-moe-matched-model8k-2026-10-28.json'),
    ('r463-hc-fixed-surface-model256k','qwen-hc-fixed-surface-model256k-2026-10-27.json')]:
    h=R/'evidence/q2-ar-prefill-recovery-20261019'/experiment
    p=read(h/'window-plan.json');root=h/p['label'];strong=read(root/'strong-closure.json')
    path=root/'independent-review.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==strong['artifact_hashes']['independent-review.json']
    review=read(path);out=m.statistics(review,p)
    original=read(R/'docs/development/validation'/receipt)
    if 'points' in original:
        original_points=original['points']
    else:
        published=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-MODEL256K-R463.csv'
        assert hashlib.sha256(published.read_bytes()).hexdigest()==original['outputs'][str(published.relative_to(R))]
        with published.open()as stream:rows=list(csv.DictReader(stream))
        original_points=[dict(context=int(x['context']),
            control=dict(PP=float(x['OFF_PP_tps']),AR=float(x['OFF_AR_tps'])),
            candidate=dict(PP=float(x['ON_PP_tps']),AR=float(x['ON_AR_tps'])),
            PP_positive_pairs=int(x['PP_positive_pairs']))for x in rows]
    assert len(out['points'])==len(original_points)
    for a,b in zip(out['points'],original_points,strict=True):
        for arm in ['control','candidate']:
            for key in ['PP','AR']:assert math.isclose(a[arm][key],b[arm][key],rel_tol=1e-13)
        assert a['context']==b['context'] and a['PP_positive_pairs']==b['PP_positive_pairs']
    for label in ['PP','AR']:
        a=out['summary']['full_curve_equal_token'][label]
        b=original['summary']['full_curve_equal_token'][label]
        for key in ['control_tps','candidate_tps','delta_percent']:assert math.isclose(a[key],b[key],rel_tol=1e-11,abs_tol=1e-12)
        assert len(a['paired_delta_percent'])==len(b['paired_delta_percent'])==2
        for x,y in zip(a['paired_delta_percent'],b['paired_delta_percent'],strict=True):assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-12)
    oracles.append(dict(experiment=experiment,cells=len(out['points']),samples=out['samples_retained']))
    if p['same_executable_path']:
        with tempfile.TemporaryDirectory(prefix='CPU-hc-publication-')as tmp:
            rendered=m.render(review,p,tmp,'CPU-fixture')
            f=Path(tmp)/'CPU-fixture.csv'
            with f.open()as stream:rows=list(csv.DictReader(stream))
            assert len(rows)==len(p['depths']) and int(rows[-1]['context'])==p['depths'][-1]
            with(Path(tmp)/'CPU-fixture-SAMPLES.csv').open()as stream:samples=list(csv.DictReader(stream))
            assert len(samples)==6*len(p['depths'])
            assert b'\r'not in f.read_bytes()
            # Reporting labels cannot alter any rate, sample or default result.
            custom=m.render(review,p,tmp,'CPU-indexer-fixture',
                title='Matched indexer corpus-walk results',variant='indexer reuse8')
            for key in ('points','summary','samples_retained','measured_samples','warmup_samples'):
                assert custom[key]==rendered[key]
            assert f.read_bytes()==(Path(tmp)/'CPU-indexer-fixture.csv').read_bytes()
            assert (Path(tmp)/'CPU-fixture-SAMPLES.csv').read_bytes()==(Path(tmp)/'CPU-indexer-fixture-SAMPLES.csv').read_bytes()
            original_text=(Path(tmp)/'CPU-fixture.md').read_text()
            assert original_text.startswith('<!-- SPDX-License-Identifier: MIT -->\n# Matched HC corpus-walk results\n')
            assert 'private process-static HC OFF/ON.' in original_text
            custom_text=(Path(tmp)/'CPU-indexer-fixture.md').read_text()
            assert custom_text==original_text.replace('Matched HC corpus-walk results','Matched indexer corpus-walk results').replace('private process-static HC OFF/ON.','private process-static indexer reuse8 OFF/ON.')
    # Copy small record branches only; raw full profile ledgers stay immutable.
    for name,edit in [
        ('exclude slow sample',lambda q:q.__setitem__('excluded_samples',1)),
        ('reorder ABBA',lambda q:q['runs'].__setitem__(3,q['runs'][2])),
        ('drop last frontier',lambda q:q['runs'][3]['points'].pop()),
        ('wrong final output',lambda q:q['runs'][3]['points'][-1]['native_output_ids'].__setitem__(0,-1)),
        ('wrong final prefix',lambda q:q['runs'][3]['points'][-1].__setitem__('physical_input_sha256','0'*64)),
        ('zero final PP',lambda q:q['runs'][3]['points'][-1].__setitem__('prefill_ns',0)),
        ('float duration',lambda q:q['runs'][3]['points'][-1].__setitem__('decode_ns',1.5)),
        ('wrong token divisor',lambda q:q['points'][-1]['control'].__setitem__('PP',q['points'][-1]['control']['PP']*2)),
        ('nonfinite rate',lambda q:q['points'][-1].__setitem__('PP_delta_percent',float('nan'))),
        ('false positive pair',lambda q:q['points'][-1].__setitem__('PP_positive_pairs',9)),
        ('filter published cell',lambda q:q['points'].pop()),
        ('wrong counted frontiers',lambda q:q.__setitem__('measured_frontiers',1)),
        ('missing profile ledger',lambda q:q.__setitem__('profile_ledgers',[])),
        ('unclosed profile interval',lambda q:q['profile_ledgers'][0]['interval_deltas_ns'].__setitem__('gap_ns',q['profile_ledgers'][0]['interval_deltas_ns']['gap_ns']+1))]:
        q=dict(review,runs=copy.deepcopy(review['runs']),points=copy.deepcopy(review['points']),profile_ledgers=copy.deepcopy(review['profile_ledgers']))
        edit(q);reject(experiment+': '+name,lambda q=q:m.statistics(q,p))
h=R/'evidence/q2-ar-prefill-recovery-20261019/r520-indexer-reuse8-normal256k'
p=read(h/'window-plan.json');root=h/p['label'];strong=read(root/'strong-closure.json')
path=root/'independent-review.json'
assert hashlib.sha256(path.read_bytes()).hexdigest()==strong['artifact_hashes']['independent-review.json']
review=read(path);expected=m.statistics(review,p)
with tempfile.TemporaryDirectory(prefix='CPU-normal-corpus-publication-')as tmp:
    reject('distinct normal binaries without explicit publication mode',lambda:m.render(review,p,tmp,'wrong-mode'))
    rendered=m.render(review,p,tmp,'normal-delivery',normal_delivery=True)
    for k in ['points','summary','samples_retained','measured_samples','warmup_samples']:
        assert rendered[k]==expected[k]
    assert rendered['samples_retained']==768 and len(rendered['points'])==128
    text=(Path(tmp)/'normal-delivery.md').read_text()
    assert 'Distinct normal control/candidate executables' in text
    assert 'private process-static'not in text and '| Control PP | Candidate PP |'in text
    for name,edit in [
        ('mixed binary mode',lambda q:q.__setitem__('same_binary',True)),
        ('same executable flag',lambda q:q.__setitem__('same_executable_path',True)),
        ('not automatic',lambda q:q.__setitem__('normal_candidate_automatic',False)),
        ('changed selected runtime',lambda q:q.__setitem__('normal_selected_runtime_unchanged',False)),
        ('changed selected build',lambda q:q.__setitem__('selected_normal_build_unchanged',False)),
        ('already promoted',lambda q:q.__setitem__('candidate_is_normal_default',True)),
        ('same digest',lambda q:q.__setitem__('candidate_binary_sha256',q['control_binary_sha256'])),
        ('bad digest',lambda q:q.__setitem__('candidate_binary_sha256','0'*63)),
        ('same path',lambda q:q['local_inputs'].__setitem__('qwen-candidate',q['local_inputs']['qwen-control'])),
        ('bad path type',lambda q:q['local_inputs'].__setitem__('qwen-control',None))]:
        q=copy.deepcopy(p);edit(q)
        reject('normal delivery: '+name,lambda q=q:m.comparison_description(q,'normal fixture',True))
oracles.append(dict(experiment='r520-normal-delivery',cells=128,samples=768))
print(json.dumps(dict(passed=True,CPU_only=True,new_GPU_work=False,oracles=oracles,negative_controls=refusals,
    all_published_cells_and_equal_token_aggregates_reproduced=True,no_unchanged_benchmark_rerun=True)))
