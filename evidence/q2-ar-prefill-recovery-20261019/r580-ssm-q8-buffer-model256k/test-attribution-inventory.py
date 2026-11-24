# SPDX-License-Identifier: MIT
"""Static coverage over retained reached geometry; not current trace qualification."""
import ast,hashlib,json,os
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
source=H/'attribute-result.py';body=source.read_text();prefix=body[:body.index('plan = read(H / "window-plan.json")')]
namespace={'__file__':str(source.resolve()),'__name__':'attribution_static_inventory'}
exec(compile(prefix,str(source),'exec'),namespace)
namespace['plan']=read(H/'window-plan.json')
tree=ast.parse(body)
loops=[n for n in ast.walk(tree)if isinstance(n,ast.For)and isinstance(n.target,ast.Name)and n.target.id=='event']
assert len(loops)==1
statements=loops[0].body[:3]
assert [type(n).__name__ for n in statements]==['Assign','If','Assign']
code=compile(ast.Module(body=statements,type_ignores=[]),str(source),'exec')
prior=H.parent/'r570-hc-moe-balanced-model256k';p=read(prior/'window-plan.json');run=prior/p['label']
strong=read(run/'strong-closure.json');saved=run/'independent-review.json'
assert sha(saved)==strong['artifact_hashes']['independent-review.json']
review=read(saved);assert review['passed']
control=review['profiles'][0];assert control['candidate']is False
geometries={(row[0],row[4])for chunk in control['chunks']for row in chunk['normalized_all_kernel_geometry']}
found={}
def classify(name,gx):
    namespace['event']=dict(Kernel_Name=name,Grid_Size_X=str(gx))
    exec(code,namespace);return namespace['family']
for name,gx in geometries:
    role=classify(name,gx);assert role!='UNCLASSIFIED';found[(name,gx)]=role
expected={r['family']for r in read(prior/'profile-attribution.json')['full_prefill_families']if not r['candidate']}
assert set(found.values())==expected
plan=namespace['plan'];native=plan['native_ssm_kernel'];private=plan['candidate_ssm_kernel']
assert (native,4096)in geometries
assert classify(native,4096)==classify(private,4096)=='Q8-stored SSM input projection/convolution'
wrong=private.replace('DenseF16SsmQ8AddressKernel<2,','DenseF16SsmQ8AddressKernel<3,')
assert wrong!=private
try:classify(wrong,4096)
except AssertionError:pass
else:raise AssertionError('An unqualified SSM alias was classified')
out=dict(passed=True,CPU_only=True,GPU_used=False,current_trace_qualified=False,
    retained_control_profile_geometry_pairs=len(geometries),retained_families=len(expected),
    retained_unclassified=0,declared_new_SSM_role_correct=True,unqualified_SSM_alias_refused=True,
    exact_current_classification_loop_exercised=True,source_sha256=sha(source),
    retained_review_sha256=sha(saved),retained_review_path=str(saved.relative_to(R)),
    test_source_sha256=sha(Path(__file__)),future_grant=False)
(H/'attribution-inventory-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out),flush=True)
