# SPDX-License-Identifier: MIT
"""CPU-only full-range arithmetic replay; no new R702 GPU evidence."""
import ast,copy,hashlib,json,math
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'r653-ssm-grid4-fixed-model256k'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
old=read(P/'window-plan.json');root=P/old['label'];strong=read(root/'strong-closure.json')
assert strong['passed'] and strong['independent_review_exit_code']==0
assert sha(root/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
assert sha(root/'strong-closure.json')==read(P/'verification.json')['strong_sha256']
d=read(root/'independent-review.json');published=read(P/'result.json')
assert d['passed'] and published['passed']
runs=d['runs'];assert len(runs)==6
assert all(len(x['points'])==128 for x in runs)
assert sum(len(x['points']) for x in runs)==768
depths=list(range(2048,262145,2048));ns=dict(DEPTHS=depths)
sources={}
for filename,name in [('review.py','rates'),('analyze-result.py','rate')]:
    file=H/filename;tree=ast.parse(file.read_text())
    node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(file), 'exec'),ns)
    sources[filename]=sha(file)
rows=ns['rates'](runs);assert len(rows)==128
measured=[x for x in runs if x['performance_assessed']];assert len(measured)==4
assert [x['case'] for x in measured]==['control-a','candidate-a','candidate-b','control-b']
checks=0
def equal(a,b):
    global checks
    assert math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-10),(a,b)
    checks+=1
def independent(xs,key,tokens):return Fraction(len(xs)*tokens*10**9,sum(x[key] for x in xs))
for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
    for candidate,label in [(False,'control'),(True,'candidate')]:
        arm=[x for x in measured if x['candidate'] is candidate]
        points=[pt for x in arm for pt in x['points']]
        value=independent(points,key,tokens)
        equal(ns['rate'](arm,key,tokens),value)
        equal(value,published['aggregate'][phase][label+'_tps'])
    for index,row in enumerate(rows):
        assert row['context']==depths[index]
        values=[]
        for candidate,label in [(False,'control'),(True,'candidate')]:
            pts=[x['points'][index] for x in measured if x['candidate'] is candidate]
            value=independent(pts,key,tokens);values.append(value)
            equal(row[label][phase],value)
        equal(row[phase+'_delta_percent'],100*(values[1]/values[0]-1))
        positives=0
        for suffix in ['a','b']:
            a=next(x for x in measured if x['case']=='control-'+suffix)['points'][index][key]
            b=next(x for x in measured if x['case']=='candidate-'+suffix)['points'][index][key]
            positives+=b<a
        assert row[phase+'_positive_pairs']==positives

# Independently detect a dropped final frontier and ensure that the final
# point is actually used, while predeclared warmup timings cannot affect rates.
negative=[]
changed=copy.deepcopy(runs)
for run in changed:
    if not run['performance_assessed']:
        for pt in run['points']:pt['prefill_ns']*=11;pt['decode_ns']*=17
assert ns['rates'](changed)==rows
for phase,key in [('PP','prefill_ns'),('AR','decode_ns')]:
    changed=copy.deepcopy(runs)
    next(x for x in changed if x['case']=='candidate-b')['points'][-1][key]*=2
    got=ns['rates'](changed)
    assert got[:-1]==rows[:-1] and got[-1]['candidate'][phase]!=rows[-1]['candidate'][phase]
    negative.append('last-frontier-'+phase)
changed=copy.deepcopy(runs);next(x for x in changed if x['case']=='candidate-b')['points'].pop()
try:ns['rates'](changed)
except IndexError:negative.append('missing-last-frontier')
else:raise AssertionError('Missing final frontier accepted')
order_file=H/'context-orders.py';order_tree=ast.parse(order_file.read_text());order_ns=dict(Fraction=Fraction)
for name in ['context_orders','sign_counts']:
    node=next(x for x in order_tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(order_file),'exec'),order_ns)
sources[order_file.name]=sha(order_file)
strata=order_ns['context_orders'](runs,depths);assert len(strata)==128
for index,row in enumerate(strata):
    assert row['context']==depths[index]
    for suffix,label in [('a','AB'),('b','BA')]:
        control_point=next(x for x in measured if x['case']=='control-'+suffix)['points'][index]
        candidate_point=next(x for x in measured if x['case']=='candidate-'+suffix)['points'][index]
        for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
            assert row[label][phase+'_control_ns']==control_point[key]
            assert row[label][phase+'_candidate_ns']==candidate_point[key]
            a=Fraction(tokens*10**9,control_point[key]);b=Fraction(tokens*10**9,candidate_point[key])
            delta=100*(b/a-1);equal(row[label][phase+'_delta_percent'],delta)
            assert row[label][phase+'_sign']==((delta>0)-(delta<0))
# All order-sign pairs, including exact ties, are classified without a floor.
sign_cases=[dict(AB=dict(PP_sign=a),BA=dict(PP_sign=b)) for a in [-1,0,1] for b in [-1,0,1]]
assert order_ns['sign_counts'](sign_cases,'PP')==dict(both_positive=1,both_negative=1,opposed=2,includes_tie=5)
changed=copy.deepcopy(runs)
for run in changed:
    if not run['performance_assessed']:
        for point in run['points']:point['prefill_ns']*=19;point['decode_ns']*=23
assert order_ns['context_orders'](changed,depths)==strata
changed=copy.deepcopy(runs)
next(x for x in changed if x['case']=='candidate-b')['points'][-1]['prefill_ns']*=2
got=order_ns['context_orders'](changed,depths)
assert got[:-1]==strata[:-1] and got[-1]['AB']==strata[-1]['AB'] and got[-1]['BA']!=strata[-1]['BA']
negative.append('last-context-BA-stratum')
out=dict(passed=True,CPU_only=True,GPU_used=False,new_model_requests=0,
    actual_R702_qualification=False,historical_source_run=old['label'],
    historical_review_sha256=sha(root/'independent-review.json'),historical_strong_sha256=sha(root/'strong-closure.json'),
    points=128,raw_warmup_and_measured_samples=768,measured_samples=512,
    independent_Fraction_comparisons=checks,warmup_timings_cannot_change_means=True,
    all128_AB_BA_PP_AR_strata_checked=True,all9_order_sign_pairs_checked=True,
    negative_controls=negative,source_sha256=sources,no_historical_timings_reused_as_R702_results=True)
(H/'postprocessing-rate-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
