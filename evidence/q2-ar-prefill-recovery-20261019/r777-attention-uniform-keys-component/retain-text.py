# SPDX-License-Identifier: MIT
"""Retain bounded source/receipts; exclude binaries, archives and raw arrays."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
allowed={'.py','.json','.sha256','.stdout','.stderr','.log','.jsonl','.xml','.txt'}
files=set()
for n in ('r774-attention-uniform-keys-preparation','r775-attention-uniform-keys-build','r776-attention-uniform-keys-build-r2','r777-attention-uniform-keys-component'):
 d=E/n
 files.update(p for p in d.iterdir()if p.is_file()and p.suffix in allowed)
 for name in ('*thermal','before-*','first-read-only-timeout'):
  for directory in d.glob(name):
   if directory.is_dir():files.update(p for p in directory.rglob('*')if p.is_file()and p.suffix in allowed)
 plan=d/'masked-build-plan.json'
 if not plan.exists():plan=d/'window-plan.json'
 if not plan.exists():continue
 root=d/json.loads(plan.read_bytes())['label']
 files.update(p for p in root.iterdir()if p.is_file()and p.suffix in allowed)
 if (root/'workspace').is_dir():
  w=root/'workspace'
  files.update(p for p in w.iterdir()if p.is_file()and p.suffix in allowed)
  files.update(p for p in w.rglob('ISA-audit.json'))
  files.update(p for p in w.rglob('composition.json'))
  files.update(p for p in w.rglob('qualification-composition.json'))
  files.update(p for p in w.rglob('compile_commands.json'))
  files.update(p for p in w.rglob('*-ISA.txt'))
  for part in ('independent-numerical-images','independent-linked-images'):
   if(root/part).exists():files.update(p for p in(root/part).iterdir()if p.is_file()and p.suffix in allowed)
 if(root/'numerical').exists():files.update(p for p in(root/'numerical').rglob('*')if p.is_file()and p.suffix in allowed)
files.discard(H/'retained-text-inventory.json')
rows=[]
for p in sorted(files):
 assert p.stat().st_size<2*1024**2,p
 assert p.name not in ('arrays.bin.gz','arrays.bin') and p.suffix not in ('.hsaco','.o','.a'),p
 raw=p.read_bytes();text=raw.decode();target=p
 if '\r' in text or any(line.rstrip(' \t')!=line for line in text.splitlines())or text.endswith('\n\n'):
  target=H/'frozen-text'/(str(p.relative_to(E)).replace('/','__')+'.json');target.parent.mkdir(exist_ok=True)
  target.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(p.relative_to(R)),sha256=sha(p),utf8=text,unchanged_frozen_source=True),indent=2)+'\n')
  assert json.loads(target.read_bytes())['utf8'].encode()==raw
 rows.append(dict(original_path=str(p.relative_to(R)),original_sha256=sha(p),retained_path=str(target.relative_to(R)),retained_sha256=sha(target),bytes=len(raw)))
result=dict(passed=True,raw_numerical_arrays_or_binaries_included=False,original_frozen_sources_unchanged=True,records=rows,total_original_bytes=sum(r['bytes']for r in rows))
(H/'retained-text-inventory.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,records=len(rows),bytes=result['total_original_bytes'],envelopes=sum(r['original_path']!=r['retained_path']for r in rows))))
