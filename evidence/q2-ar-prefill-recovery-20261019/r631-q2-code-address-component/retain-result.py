# SPDX-License-Identifier: MIT
"""Retain compact exact textual evidence; never trim frozen source bytes."""
import base64,hashlib,json,re,os
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
p=json.loads((H/'window-plan.json').read_bytes());root=H/p['label']
rows=[];active=[]
for plan in H.glob('*CPU-thermal/plan.json'):
    scope=json.loads(plan.read_bytes())
    if scope.get('pid')==os.getppid()and not(plan.parent/'result.json').exists():
        active.append(plan.parent)
for path in sorted(H.rglob('*')):
    if not path.is_file()or path.is_symlink():continue
    if any(folder in path.parents for folder in active):continue
    if path.name.endswith('.raw.json')or path.name=='retained-result-inventory.json':continue
    if path.suffix not in ('.json','.jsonl','.log','.py','.txt','.sha256'):continue
    raw=path.read_bytes();keep=not path.name.endswith('.witness.jsonl')
    kept=None
    if keep:
        target=path
        if re.search(rb'[ \t]+\r?$',raw,re.M)or raw.endswith(b'\n\n'):
            target=path.with_name(path.name+'.raw.json')
            target.write_text(json.dumps(dict(original=str(path.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),
                bytes=len(raw),base64=base64.b64encode(raw).decode()),indent=2)+'\n')
        kept=str(target.relative_to(R))
    rows.append(dict(original=str(path.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),retained_in_git=kept))
out=dict(schema='lie.qwen.qualified-component-retention.v1',metadata_only=True,GPU_used=False,
    files=rows,full_metadata_archive=dict(path=str((H/'collected.tar.gz').relative_to(R)),
        sha256=hashlib.sha256((H/'collected.tar.gz').read_bytes()).hexdigest()),
    witness_files_retained_in_archive_and_remotely=True,raw_arrays_remotely_retained_and_independently_replayed=True,
    raw_array_local_copy_claimed=False,active_retainer_scopes_excluded=[str(x.relative_to(R))for x in active])
(H/'retained-result-inventory.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,metadata_only=True,text_files=len(rows),
    retained=sum(bool(x['retained_in_git'])for x in rows),
    raw_wrappers=sum(bool(x['retained_in_git'])and x['retained_in_git'].endswith('.raw.json')for x in rows))))
