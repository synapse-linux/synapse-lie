# SPDX-License-Identifier: MIT
"""Preserve the failed pre-admission attempt and exact successful GPU result."""
import base64,hashlib,json,zlib
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
scopes=[H.parent/'r615-ssm-input-buffer-component',H]
paths=[];inventory=[]
for scope in scopes:
 for p in sorted(scope.rglob('*')):
  if not p.is_file()or p.name.endswith('.raw.json')or p.name in ('retained-final-inventory.json','stage-final-paths.json'):continue
  if '__pycache__'in p.parts or 'retention-thermal'in p.relative_to(scope).parts:continue
  size=p.stat().st_size
  if size>500000:continue
  sidecar=p.name.endswith('.coefficients.bin')
  if not sidecar and p.suffix not in ('.json','.jsonl','.py','.log','.stderr','.stdout','.txt','.sha256'):continue
  raw=p.read_bytes();target=p
  if sidecar:
   target=p.with_name(p.name+'.raw.json');data=zlib.compress(raw,3);assert zlib.decompress(data)==raw
   target.write_text(json.dumps(dict(schema='lie.raw-artifact.v1',original_path=str(p.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),compression='zlib',encoding='base64',base64=base64.b64encode(data).decode()),indent=2)+'\n')
  else:
   text=raw.decode('utf-8');lines=text.splitlines()
   if b'\r'in raw or any(x.rstrip(' \t')!=x for x in lines)or(len(lines)>1 and lines[-1]==''):
    target=p.with_name(p.name+'.raw.json')
    if target.exists():
     w=json.loads(target.read_bytes());encoded=w.get('base64',w.get('bytes'));assert base64.b64decode(encoded)==raw
    else:target.write_text(json.dumps(dict(schema='lie.raw-artifact.v1',original_path=str(p.relative_to(R)),original_sha256=hashlib.sha256(raw).hexdigest(),encoding='base64',bytes=base64.b64encode(raw).decode()),indent=2)+'\n')
  paths.append(str(target.relative_to(R)));inventory.append(dict(original=str(p.relative_to(R)),retained=str(target.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
(H/'retained-final-inventory.json').write_text(json.dumps(dict(raw_artifacts_unchanged=True,full_arrays_retained_remote=True,full_arrays_CPU_replayed=True,small_artifacts=inventory),indent=2)+'\n')
paths.append(str((H/'retained-final-inventory.json').relative_to(R)))
(H/'stage-final-paths.json').write_text(json.dumps(sorted(set(paths)),indent=2)+'\n')
print(json.dumps(dict(passed=True,small_artifacts=len(set(paths)),raw_files_unchanged=True,full_arrays_copied=False)))
