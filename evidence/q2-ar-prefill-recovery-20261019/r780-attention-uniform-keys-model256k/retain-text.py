# SPDX-License-Identifier: MIT
"""Retain fixed text evidence, excluding running transcripts and binary artifacts."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
allowed={'.py','.json','.sha256','.stdout','.stderr','.log','.jsonl','.xml','.txt'}
files=set()
for n in ['r778-attention-uniform-keys-model-preparation','r779-attention-uniform-keys-model-build']:
 d=E/n;files.update(p for p in d.iterdir()if p.is_file()and p.suffix in allowed)
 for pattern in ['*thermal','first-post-review-failure']:
  for sub in d.glob(pattern):
   if sub.is_dir():files.update(p for p in sub.rglob('*')if p.is_file()and p.suffix in allowed)
 plan=d/'masked-build-plan.json'
 if plan.exists():
  root=d/json.loads(plan.read_bytes())['label'];files.update(p for p in root.iterdir()if p.is_file()and p.suffix in allowed)
  w=root/'workspace';files.update(p for p in w.iterdir()if p.is_file()and p.suffix in allowed)
  for pat in ['compile_commands.json','model-composition.json','*junit*.xml','*JUnit*.xml']:
   files.update(w.rglob(pat))
# R780 is running. Freeze only immutable plan/controls/source and a completed
# observation snapshot. Live SSH/driver journals are collected after closure.
files.update(p for p in H.iterdir()if p.is_file()and p.suffix in allowed and not(p.name.startswith(('actual-window-', 'lie-q2-attention-uniform-keys-model256k-', 'pre-test-')))and p.name!='retained-text-inventory.json')
for sub in [H/'method-thermal',H/'fresh-state-tests-thermal',
            H/'closed-decode-intake-thermal',H/'closed-decode-intake-r2-thermal']:
 files.update(p for p in sub.rglob('*')if p.is_file()and p.suffix in allowed)
for failure in ['first-pair-readonly-transport-timeout','first-decode-intake-size-refusal']:
 files.update(p for p in (H/failure).iterdir()if p.is_file()and p.suffix in allowed)
files.add(H/'kernel-descriptor-layout.cpp')
files.update(p for p in (H/'descriptor-resource-check').iterdir()if p.is_file()and p.suffix in allowed)
rows=[]
for p in sorted(files):
 assert p.stat().st_size<2*1024**2,p
 raw=p.read_bytes();value=raw.decode();target=p
 if '\r'in value or any(line.rstrip(' \t')!=line for line in value.splitlines())or value.endswith('\n\n')or(p.suffix=='.json'and not raw):
  target=H/'frozen-text'/(str(p.relative_to(E)).replace('/','__')+'.json');target.parent.mkdir(exist_ok=True)
  target.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(p.relative_to(R)),sha256=sha(p),utf8=value,unchanged_frozen_source=True),indent=2)+'\n')
  assert json.loads(target.read_bytes())['utf8'].encode()==raw
 rows.append(dict(original_path=str(p.relative_to(R)),original_sha256=sha(p),retained_path=str(target.relative_to(R)),retained_sha256=sha(target),bytes=len(raw)))
result=dict(passed=True,raw_numerical_arrays_or_binaries_included=False,original_frozen_sources_unchanged=True,running_transcripts_not_snapshotted=True,records=rows)
(H/'retained-text-inventory.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,records=len(rows),bytes=sum(r['bytes']for r in rows),envelopes=sum(r['retained_path']!=r['original_path']for r in rows))))
