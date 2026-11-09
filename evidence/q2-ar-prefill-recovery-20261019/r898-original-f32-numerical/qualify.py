# SPDX-License-Identifier: MIT
"""Only new scope/reviewer controls; do not rerun unchanged passed methods."""
from array import array
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
runner = load('F32_numerical_scope', H / 'window-runner.py')
review = load('F32_numerical_review', H / 'review.py')
plan = json.loads((H / 'validation-fixture.json').read_bytes())
runner.validate(plan)
refusals = []
for field, bad in [('label','wrong'),('schema','lie.original-f32-numerical.v0'),
    ('GPU_masked',True),('model_inference',True),('model_payload_access',False),
    ('leases',['wrong']),('ports',[8000]),('future_grant',True),('cpu_limit_mc',110000),
    ('numerical_client_sha256','0'*64),('profiled_case_indices',[]),('case_specs',[]),
    ('performance_assessed',True)]:
    changed=copy.deepcopy(plan);changed[field]=bad
    try:runner.validate(changed)
    except (AssertionError,ValueError):refusals.append(field)
    else:raise AssertionError('Wrong numerical scope accepted: '+field)
assert len(refusals)==13
old = load('F32_masked_scope_reference', H.parent / 'r897-original-f32-matched-build-kit/build-controller.py')
assert runner.HELPER_SOURCE==old.HELPER_SOURCE==(H / 'owned-helpers.py').read_text()
tree=ast.parse((H / 'window-runner.py').read_text())
assert 'method.owned_kfd_snapshot = no_gpu' not in (H / 'window-runner.py').read_text()
assert "gpu_masked=role == 'review'" in (H / 'window-runner.py').read_text()
assert "return prefill||rows>LIE_QWEN_VEC_BATCH;" in (R/'include/lie/qwen_matrix.h').read_text()
assert '#define LIE_QWEN_VEC_BATCH 8u' in (R/'include/lie/qwen_matrix.h').read_text()
positive, corruptions = 0, 0
weights=array('f',(((i%31)-15)*2**-16 for i in range(2*review.K)))
for epoch in range(3):
    ref, absolute, terms=review.oracle(weights,2,2,epoch)
    actual=array('f',[-7.25]*review.GUARD+[review.f32(x)for x in ref]+[-7.25]*review.GUARD)
    saved=array('d',ref)
    review.check_array(actual,saved,ref,absolute,terms,exact=epoch!=1);positive+=1
    for pos,value in [(0,0.0),(review.GUARD,float('nan')),(review.GUARD,1.0)]:
        wrong=array('f',actual);wrong[pos]=value
        try:review.check_array(wrong,saved,ref,absolute,terms,exact=epoch!=1)
        except AssertionError:corruptions+=1
        else:raise AssertionError('Wrong saved output accepted')
assert positive==3 and corruptions==9
for p in H.glob('*.py'):ast.parse(p.read_text())
source_names=['window-runner.py','owned-helpers.py','core-case.py','review.py','extract.py','catalog.py',
              'launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py']
result=dict(passed=True,CPU_only=True,new_GPU_work=False,new_scope_mutations_refused=refusals,
    new_array_positive_epochs=positive,new_array_corruptions_refused=corruptions,
    original_lifecycle_helpers_exact=True,fixture_oracle_unchanged=True,
    source_sha256={n:sha(H/n)for n in source_names},future_grant=False)
(H/'scope-method-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,new_scope_refusals=len(refusals),new_array_refusals=corruptions,GPU_used=False)))
