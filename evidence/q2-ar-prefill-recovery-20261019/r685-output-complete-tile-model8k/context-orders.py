# SPDX-License-Identifier: MIT
"""Reuse the already independently tested pure order arithmetic, without old timings."""
import ast,csv,hashlib,json
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];strong=read(root/'strong-closure.json')
assert read(H/'verification.json')['passed'] and read(H/'independent-exact-CPU-replay.json')['passed']
assert sha(root/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
prior=H.parent/'r653-ssm-grid4-fixed-model256k';helper=prior/'context-orders.py'
assert sha(helper)==read(prior/'postprocessing-rate-checks.json')['source_sha256']['context-orders.py']
namespace=dict(Fraction=Fraction)
tree=ast.parse(helper.read_text())
for name in ['context_orders','sign_counts']:
    node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(helper),'exec'),namespace)
rows=namespace['context_orders'](read(root/'independent-review.json')['runs'],p['depths'])
assert len(rows)==4
out=dict(passed=True,source_review_sha256=sha(root/'independent-review.json'),rows=rows,
    PP_sign_counts=namespace['sign_counts'](rows,'PP'),AR_sign_counts=namespace['sign_counts'](rows,'AR'),
    pure_math_helper=str(helper.relative_to(R)),pure_math_helper_sha256=sha(helper),historical_timings_used=False)
(H/'context-orders.json').write_text(json.dumps(out,indent=2)+'\n')
with (H/'context-orders.csv').open('w',newline='') as f:
    fields=['context']+[order+'_'+key for order in ['AB','BA'] for key in rows[0][order]]
    writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
    for row in rows:
        flat=dict(context=row['context'])
        for order in ['AB','BA']:flat.update({order+'_'+k:v for k,v in row[order].items()})
        writer.writerow(flat)
print(json.dumps(dict(passed=True,rows=4,historical_timings_used=False)))
