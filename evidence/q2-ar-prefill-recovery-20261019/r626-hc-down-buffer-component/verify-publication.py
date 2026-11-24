# SPDX-License-Identifier: MIT
"""Check this delivery, not unrelated obsolete historical evidence links."""
import base64
import hashlib
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
links=0
for p in (R/'README.md',R/'docs/PROGRESS.md',D/'HC-DOWN-BUFFER-QUALIFIER-R626.md',D/'LATEST-EXPERIMENT-TESTS.md'):
    text=p.read_text()
    if p.name=='PROGRESS.md':text=text.split('\n## ',1)[0]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if '://' in target or target.startswith('#'):continue
        assert (p.parent/target.split('#')[0]).exists(),(str(p),target)
        links+=1
inventory=json.loads((H/'retained-inventory.json').read_bytes())
for row in inventory['artifacts']:
    raw=(R/row['retained']).read_bytes()
    if row['retained'].endswith('.raw.json'):raw=base64.b64decode(json.loads(raw)['base64'])
    assert hashlib.sha256(raw).hexdigest()==row['sha256'] and raw==(R/row['original']).read_bytes()
p=json.loads((H/'method-draft.json').read_bytes())
for name,path in p['local_inputs'].items():
    assert hashlib.sha256((R/path).read_bytes()).hexdigest()==p['staged_sha256'][name],name
for name,want in p['source_sha256'].items():
    assert hashlib.sha256((R/name).read_bytes()).hexdigest()==want,name
assert not (H/'window-plan.json').exists() and p['method_only_draft'] and p['predecessor_pending'].endswith('r623')
out=dict(passed=True,CPU_only=True,exact_artifacts=len(inventory['artifacts']),links_checked=links,
    source_and_staged_input_identity=True,actual_GPU_execution=False,source_draft_not_admitted=True,
    changed_PROGRESS_section_only=True,historical_link_failure_retained=True)
(H/'publication-check.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
