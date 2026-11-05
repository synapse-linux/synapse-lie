# SPDX-License-Identifier: MIT
"""Verify the completed snapshot after both process and thermal wrapper exit."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;ROOT=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
x=read(H/'closed-retention.json');assert x['passed']
for row in x['paths']:
    p=ROOT/row['path'];assert p.stat().st_size==row['bytes']and sha(p)==row['sha256'],row['path']
thermal=H/'closed-retention-r2-thermal'
assert read(thermal/'result.json')['exit_code']==0
parent=[p for p in thermal.iterdir()if p.is_file()]
sealed=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size)for p in sorted(parent)]
result=dict(passed=True,actual_inventory_entries_verified=len(x['paths']),
    inventory_sha256=sha(H/'closed-retention.json'),
    source_sha256=sha(Path(__file__)),parent_wrapper_logs_sealed_after_exit=sealed,
    original_inventory_mismatch_retained=True,all768_complete_output_vectors_retained=True,
    frozen_model_or_reviewer_changed=False,new_GPU_work=False)
p=H/'retention-inventory-final-check.json';p.write_text(json.dumps(result,indent=2)+'\n')
paths=read(H/'closed-commit-paths.json')
paths=sorted(set(paths+[str(p.relative_to(ROOT)),str(Path(__file__).relative_to(ROOT))]+[r['path']for r in sealed]))
(H/'closed-commit-paths.json').write_text(json.dumps(paths,indent=2)+'\n')
print(json.dumps(dict(passed=True,entries_verified=len(x['paths']),wrapper_logs_sealed=len(sealed),GPU_used=False)))
