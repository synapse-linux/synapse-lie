# SPDX-License-Identifier: MIT
"""Retain exact small text evidence; never stage build/device/array archives."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert json.loads((H/'publication-verification.json').read_text())['passed']
paths=[];wrapped=[];binary_suffixes={'.hsaco','.o','.a','.gz','.zst','.tar','.pyc','.so','.bin'}
for sub in ['r681-current-output-intake','r682-output-fixed-preparation','r683-output-fixed-component']:
 for p in sorted((E/sub).rglob('*')):
  if not p.is_file()or p.suffix in binary_suffixes or p.name in ('fixture','fixture2','fixture3','CMakeCache.txt','cmake.check_cache','commit-paths.json'):continue
  if any(x in p.parts for x in ('CMakeFiles','__pycache__'))or any(x.startswith('refused-target-')for x in p.parent.parts):continue
  if p.name.endswith('.raw.json'):continue
  raw=p.read_bytes()
  if b'\0'in raw:continue
  try:raw.decode('utf-8')
  except UnicodeDecodeError:continue
  check=subprocess.run(['git','diff','--no-index','--check','/dev/null',str(p)],cwd=R,capture_output=True)
  if check.stdout:
   target=p.with_name(p.name+'.raw.json')
   target.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(p.relative_to(R)),sha256=sha(p),utf8=raw.decode(),unchanged_frozen_source=True),indent=2)+'\n')
   paths.append(str(target.relative_to(R)));wrapped.append(dict(original=str(p.relative_to(R)),sha256=sha(p),wrapper=str(target.relative_to(R))))
  else:paths.append(str(p.relative_to(R)))
manifest=dict(passed=True,lossless_wrappers=wrapped,raw_arrays_and_binaries_not_staged=True,files=len(paths),new_GPU_work=False)
f=H/'retention-check.json';f.write_text(json.dumps(manifest,indent=2)+'\n');paths.append(str(f.relative_to(R)))
f=H/'commit-paths.json';f.write_text(json.dumps(sorted(set(paths)),indent=2)+'\n')
print(json.dumps(dict(passed=True,text_files=len(paths),lossless_wrappers=len(wrapped),total_staged_text_bytes=sum((R/p).stat().st_size for p in paths))))
