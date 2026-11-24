# SPDX-License-Identifier: MIT
"""Reject malformed publication data using immutable full-context history."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path

H=Path(__file__).resolve().parent;E=H.parent
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
old=E/'r508-hc-moe-matched-model256k'
p=json.loads((old/'window-plan.json').read_text());root=old/p['label']
strong=json.loads((root/'strong-closure.json').read_text())
raw=(root/'independent-review.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==strong['artifact_hashes']['independent-review.json']
review=json.loads(raw);assert review['passed']
spec=importlib.util.spec_from_file_location('full_tables',H/'model-tables.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
result=m.tables(review,p);assert len(result['samples'])==768 and len(result['points'])==128
assert result['profiles_excluded_from_throughput']and result['discarded_samples']==0
rejections=[]
def reject(label,r,q):
    try:m.tables(r,q)
    except(AssertionError,KeyError,ValueError,TypeError,StopIteration):rejections.append(label)
    else:raise AssertionError('Accepted '+label)
for label,edit in [
    ('missing-last-frontier',lambda r:r['runs'][0]['points'].pop()),
    ('wrong-last-context',lambda r:r['runs'][-1]['points'][-1].__setitem__('context',8192)),
    ('zero-last-PP',lambda r:r['runs'][-1]['points'][-1].__setitem__('prefill_ns',0)),
    ('negative-last-AR',lambda r:r['runs'][-1]['points'][-1].__setitem__('decode_ns',-1)),
    ('wrong-arm',lambda r:r['runs'][3].__setitem__('candidate',False)),
    ('warmup-counted',lambda r:r['runs'][0].__setitem__('performance_assessed',True)),
    ('wrong-saved-rate',lambda r:r['points'][-1]['candidate'].__setitem__('PP',1.0)),
    ('wrong-saved-signs',lambda r:r['points'][-1].__setitem__('PP_positive_pairs',3)),
    ('missing-measured-run',lambda r:r['runs'].pop()),
    ('duplicate-run',lambda r:r['runs'].__setitem__(5,copy.deepcopy(r['runs'][4]))),
]:
    r=copy.deepcopy(review);edit(r);reject(label,r,p)
q=copy.deepcopy(p);q['depths']=q['depths'][:4];reject('short-scope-substitution',review,q)
q=copy.deepcopy(p);q['tg']=1;reject('profile-TG-as-throughput',review,q)
out=dict(passed=True,GPU_used=False,new_model_inference=False,
    input='hash-verified saved R508 full-context reviewer',
    actual_current_model_evidence=False,all128cells_and768samples_exercised=True,
    negative_controls=rejections,source_sha256=hashlib.sha256((H/'model-tables.py').read_bytes()).hexdigest(),
    historical_review_sha256=hashlib.sha256(raw).hexdigest())
(H/'model-tables-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out),flush=True)
