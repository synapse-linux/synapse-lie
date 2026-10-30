# SPDX-License-Identifier: MIT
"""Retain compact metadata in git; large exact data stay in the hashed archive."""
import base64,hashlib,json,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
v=read(H/'verification.json');p=read(H/'window-plan.json');root=H/p['label']
assert v['passed']and read(H/'independent-exact-CPU-replay.json')['passed']
archive=H/'collected.tar.zst';assert sha(archive)==v['collection_transport']['archive_sha256']
archive_record=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,
 exact_archive_retained_locally=True,archive_in_git=False,
 note='All collected large traces/output streams/full review/images remain in this exact archive and extracted local/remote evidence. Compact metadata,148 source hashes,all4 cells and all24 samples are source-controlled; no lossy rewriting or duplicate large payload is staged.')
for q in (H/'result.json',R/'docs/development/validation/qwen-ssm-lds-layout-normal-delivery-r628-2026-10-30.json'):
 d=read(q);d['large_raw_evidence']=archive_record;q.write_text(json.dumps(d,indent=2)+'\n')

paths=[];inventory=[]
for f in sorted(H.rglob('*')):
 if not f.is_file()or f.name.endswith('.raw.json')or f.name in ('stage-result-paths.json','retained-result-inventory.json','retention-final-self-check.json','publication-check.json','commit-paths.json'):continue
 if '__pycache__'in f.parts or any(part.startswith('retention')and part.endswith('thermal')for part in f.relative_to(H).parts):continue
 size=f.stat().st_size;digest=sha(f)
 raw_stream=f.name.endswith('.observations.json')or(f.parent==root and re.fullmatch(r'[0-9]+-.*\.jsonl',f.name))
 retain=not raw_stream and size<=120000 and f.suffix in ('.json','.jsonl','.log','.stderr','.csv','.py','.txt')
 target=f if retain else None
 if retain:
  raw=f.read_bytes()
  try:text=raw.decode('utf-8')
  except UnicodeDecodeError:target=None
  else:
   lines=text.splitlines()
   if b'\r' in raw or any(x.rstrip(' \t')!=x for x in lines)or(len(lines)>1 and lines[-1]==''):
    target=f.with_name(f.name+'.raw.json')
    if target.exists():
     prior=read(target);encoded=prior.get('base64',prior.get('bytes'))
     assert isinstance(encoded,str)and base64.b64decode(encoded)==raw
    else:
     target.write_text(json.dumps(dict(schema='lie.raw-artifact.v1',original_path=str(f.relative_to(R)),
      original_sha256=digest,encoding='base64',bytes=base64.b64encode(raw).decode()),indent=2)+'\n')
 if target is not None:paths.append(str(target.relative_to(R)))
 inventory.append(dict(original=str(f.relative_to(H)),bytes=size,sha256=digest,
  retained_in_git=str(target.relative_to(H))if target else None,raw_bytes_unchanged=True))
(H/'retained-result-inventory.json').write_text(json.dumps(dict(files=inventory,raw_archive=archive_record,
 raw_bytes_unchanged=True,large_raw_files_not_staged=True),indent=2)+'\n')
paths.extend([str((H/'result.json').relative_to(R)),str((H/'retained-result-inventory.json').relative_to(R))])
(H/'stage-result-paths.json').write_text(json.dumps(sorted(set(paths)),indent=2)+'\n')
state_path=H.parent/'CURRENT.json';state=read(state_path)
state['r628']['receipt_sha256']=sha(R/'docs/development/validation/qwen-ssm-lds-layout-normal-delivery-r628-2026-10-30.json')
state_path.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,compact_files=len(set(paths)),inventoried_files=len(inventory),archive_bytes=archive.stat().st_size,archive_in_git=False)))
