# SPDX-License-Identifier: MIT
"""Adapt the retained attention publication pipeline without changing rate arithmetic."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parent;R=H.parents[2];O=E/'r735-attention-chunk2048-model256k'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
names=['analyze-result.py','per-call-attribution.py','check-postprocessing.py','publish-result.py','check-publication-guards.py','verify-result.py','check-final-verifier.py']
rows=[]
for name in names:
 p=H/name;assert not p.exists(),p
 s=(O/name).read_text()
 for before,after in [('R735','R780'),('r735','r780'),('attention-chunk2048','attention-uniform-keys'),('ATTENTION-CHUNK2048','ATTENTION-UNIFORM-KEYS'),('LIE_DIAG_ATTENTION_CHUNK2048','LIE_DIAG_ATTENTION_UNIFORM_KEYS'),('2026-11-05','2026-11-06'),('Normal R718','Normal R757'),('normal R718','normal R757'),('normal_R718_unchanged','normal_R757_unchanged'),('build/attention-tagged-normal-r718','evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace/build/model'),('Same R733 executable','Same R779 executable'),('R728/R730 complete-chunk functions','R777 uniform-integer-key functions'),('R730 operator','R777 operator'),('R730 evidence','R777 evidence'),('ATTENTION-CHUNK2048-R730.md','ATTENTION-UNIFORM-KEYS-R777.md'),('the128K real-mask loss','the128K identical-mask loss'),('complete-chunk attention comparison','uniform integer attention comparison'),('Chunk PP tok/s','Uniform PP tok/s'),('Chunk AR tok/s','Uniform AR tok/s')]:s=s.replace(before,after)
 s=s.replace('selected R718 tagged functions', "R757 retained R718 tagged functions").replace('ATTENTION-UNIFORM-KEYS-R730.md','ATTENTION-UNIFORM-KEYS-R777.md')
 if name=='verify-result.py':
  s=s.replace("('first-measured-pair-proof.json', 'closed_case_reviews_sha256')]:", "('first-measured-pair-proof.json', 'closed_case_reviews_sha256'),\n                         ('closed-control-warmup-proof.json', 'closed_case_reviews_sha256')]:")
  s=s.replace("('closed-control-warmup-proof.json', 'closed_case_reviews_sha256')]:", "('closed-control-warmup-proof.json', 'closed_case_reviews_sha256'),\n                         ('closed-warmup-pair-proof.json', 'closed_case_reviews_sha256')]:")
  before="normal = read(E / 'r718-attention-tagged-normal-preparation/build-receipt.json')\nfor pin in [*normal['archives'].values(), *normal['binaries'].values()]:\n    assert sha(R / pin['path']) == pin['sha256'], pin['path']"
  after="normal_dir = E / 'r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace'\nnormal = read(normal_dir / 'build-receipt.json')\nfor pin in [*normal['archives'].values(), *normal['binaries'].values()]:\n    assert sha(normal_dir / pin['path']) == pin['sha256'], pin['path']"
  assert before in s;s=s.replace(before,after)
 ast.parse(s,filename=str(p));p.write_text(s)
 rows.append(dict(source=str((O/name).relative_to(R)),source_sha256=sha(O/name),candidate=str(p.relative_to(R)),candidate_sha256=sha(p)))
# The qualified independent rate and order mathematics remain literally the
# same AST. Identity, normal-artifact paths and private-selector labels differ.
def math_nodes(p):
 out={}
 for n in ast.parse(p.read_text()).body:
  if isinstance(n,ast.FunctionDef)and n.name in ['equal','rate']:out[n.name]=ast.dump(n,include_attributes=False)
  if isinstance(n,ast.For):
   names={x.id for x in ast.walk(n.target)if isinstance(x,ast.Name)}
   if names=={'phase','key','tokens'}:out['rates']=ast.dump(n,include_attributes=False)
   if names=={'actual'}:out['orders']=ast.dump(n,include_attributes=False)
 return out
assert len(math_nodes(O/'verify-result.py'))==4
assert math_nodes(O/'verify-result.py')==math_nodes(H/'verify-result.py')
(H/'publication-source-composition.json').write_text(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,active_model_samples_read=False,independent_integer_arithmetic_AST_sections_preserved=4,records=rows),indent=2)+'\n')
print(json.dumps(dict(passed=True,programs=len(rows),model_workload_changed=False,active_model_samples_read=False)))
