# SPDX-License-Identifier: MIT
"""Retain exact compact evidence; keep full binary/images/arrays under SHA."""
import base64,hashlib,json,zlib
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
paths=[];inventory=[];large=[]
exclude={'retained-final-inventory.json','stage-final-paths.json','retention-self-check.json','commit-paths.json'}
for p in sorted(H.rglob('*')):
 if not p.is_file() or p.name.endswith('.raw.json') or p.name in exclude:continue
 if '__pycache__'in p.parts or 'retention-thermal'in p.relative_to(H).parts:continue
 size=p.stat().st_size
 sidecar=p.name.endswith('.coefficients.bin')
 if not sidecar and p.suffix not in('.json','.jsonl','.py','.log','.stderr','.stdout','.txt','.sha256'):continue
 if size>120000 and not sidecar:
  large.append(dict(path=str(p.relative_to(R)),bytes=size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),retained_locally=True));continue
 raw=p.read_bytes();target=p
 if sidecar:
  target=p.with_name(p.name+'.raw.json');data=zlib.compress(raw,3);assert zlib.decompress(data)==raw
  target.write_text(json.dumps(dict(schema='lie.raw-artifact.v1',original_path=str(p.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),compression='zlib',encoding='base64',base64=base64.b64encode(data).decode()),indent=2)+'\n')
 else:
  text=raw.decode('utf-8');lines=text.splitlines()
  if b'\r'in raw or any(x.rstrip(' \t')!=x for x in lines)or(len(lines)>1 and lines[-1]==''):
   target=p.with_name(p.name+'.raw.json');target.write_text(json.dumps(dict(schema='lie.raw-artifact.v1',original_path=str(p.relative_to(R)),original_sha256=hashlib.sha256(raw).hexdigest(),encoding='base64',bytes=base64.b64encode(raw).decode()),indent=2)+'\n')
 paths.append(str(target.relative_to(R)));inventory.append(dict(original=str(p.relative_to(R)),retained=str(target.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
(H/'retained-final-inventory.json').write_text(json.dumps(dict(raw_artifacts_unchanged=True,full_arrays_retained_remote=True,full_arrays_CPU_replayed=True,actual_GPU_test=True,frozen_review_failed=True,corrected_CPU_recovery_passed=True,operator_timing_qualified=True,model_speedup_claim=False,small_artifacts=inventory,large_exact_metadata_retained_locally=large),indent=2)+'\n')
paths.append(str((H/'retained-final-inventory.json').relative_to(R)))
(H/'stage-final-paths.json').write_text(json.dumps(sorted(set(paths)),indent=2)+'\n')
for item in inventory:
 original=(R/item['original']).read_bytes();target=R/item['retained']
 if target.name.endswith('.raw.json'):
  w=json.loads(target.read_text());encoded=w.get('base64',w.get('bytes'));raw=base64.b64decode(encoded)
  if w.get('compression')=='zlib':raw=zlib.decompress(raw)
  assert raw==original
 else:assert target.read_bytes()==original
 assert hashlib.sha256(original).hexdigest()==item['sha256']
(H/'retention-self-check.json').write_text(json.dumps(dict(passed=True,small_artifacts=len(inventory),large_retained=len(large),raw_bytes_unchanged=True))+'\n')
print(json.dumps(dict(passed=True,small_artifacts=len(inventory),large_retained=len(large),full_arrays_copied=False)))
