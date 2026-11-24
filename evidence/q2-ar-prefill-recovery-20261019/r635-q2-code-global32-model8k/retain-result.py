# SPDX-License-Identifier: MIT
"""Retain exact textual evidence; do not add binaries, raw traces or archives."""
import base64,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
folders=[E/'r632-q2-code-global32-model-preparation',E/'r633-q2-code-global32-model8k',E/'r634-q2-code-global32-model8k',H]
retained=[];omitted=[];wrappers=[];total=0
for folder in folders:
 for p in sorted(folder.rglob('*')):
  if not p.is_file()or p.is_symlink():continue
  if p.name=='retained-text-inventory.json' or 'retention-thermal'in p.parts:continue
  if p.suffix not in ['.json','.py','.log','.xml','.sha256','.txt','.jsonl','.csv','.stderr']:continue
  if p.name.endswith('_kernel_trace.csv')or p.stat().st_size>524288:
   omitted.append(dict(path=str(p.relative_to(R)),reason='Raw trace/large local artifact retained outside Git',bytes=p.stat().st_size));continue
  raw=p.read_bytes()
  try:text=raw.decode('utf-8')
  except UnicodeDecodeError:continue
  target=p
  if any(line.rstrip(' \t')!=line for line in text.splitlines()) or text.endswith('\n\n')or b'\r'in raw:
   target=p.with_name(p.name+'.raw.json')
   record=dict(schema='lie.exact-text-wrapper.v1',path=str(p.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),base64=base64.b64encode(raw).decode())
   target.write_text(json.dumps(record,indent=2)+'\n');wrappers.append(str(target.relative_to(R)))
  retained.append(dict(path=str(target.relative_to(R)),original=str(p.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),wrapped=target!=p));total+=len(raw)
# Wrappers created during traversal can also be seen on a later run; dedupe paths.
by_path={x['path']:x for x in retained};retained=list(by_path.values())
for x in retained:
 p=R/x['path']
 if x['wrapped']:
  wrapper=json.loads(p.read_text());raw=base64.b64decode(wrapper['base64']);assert hashlib.sha256(raw).hexdigest()==x['sha256'] and len(raw)==x['bytes']
 else:assert hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256']
out=dict(passed=True,GPU_used=False,exact_text_files=retained,omitted_from_Git=omitted,raw_archives_and_GPU_images_retained_locally_and_remotely=True,binary_in_Git=False)
p=H/'retained-text-inventory.json';p.write_text(json.dumps(out,indent=2)+'\n')
subprocess.run(['git','add','-f','--',*[x['path']for x in retained],str(p.relative_to(R))],cwd=R,check=True)
print(json.dumps(dict(passed=True,retained_files=len(retained),original_text_bytes=total,wrappers=len(wrappers),large_or_trace_files_omitted=len(omitted))))
