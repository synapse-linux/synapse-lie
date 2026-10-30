# SPDX-License-Identifier: MIT
"""Retain immutable preparation text; never stage live worker output or binaries."""
import base64,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert json.loads((H/'preparation-final-check-thermal/result.json').read_text())['exit_code']==0
paths=[];records=[]
for p in sorted(H.rglob('*')):
 if not p.is_file()or p.is_symlink():continue
 if p.name=='retained-preparation-inventory.json':continue
 relative=p.relative_to(H)
 if len(relative.parts)>1 and relative.parts[0]not in ['method-thermal','freeze-controls-thermal','preparation-check-thermal','preparation-final-check-thermal']:continue
 if p.name.startswith(('actual-window','lie-q2-code-global32-model256k-20261030-r636-')):continue
 if p.suffix not in ['.py','.json','.log','.sha256']:continue
 raw=p.read_bytes();text=raw.decode('utf-8');target=p
 if any(line.rstrip(' \t')!=line for line in text.splitlines())or text.endswith('\n\n')or b'\r'in raw:
  target=p.with_name(p.name+'.raw.json');target.write_text(json.dumps(dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),base64=base64.b64encode(raw).decode()),indent=2)+'\n')
  wrapper=json.loads(target.read_text());assert base64.b64decode(wrapper['base64'])==raw
 paths.append(str(target.relative_to(R)));records.append(dict(path=str(target.relative_to(R)),original=str(p.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),wrapped=target!=p))
assert all(not n.endswith(('.hsaco','.a','.o','.zst','.bin'))for n in paths)
out=dict(passed=True,preparation_only=True,benchmark_complete=False,live_output_excluded=True,exact_text_files=records)
p=H/'retained-preparation-inventory.json';p.write_text(json.dumps(out,indent=2)+'\n');paths.append(str(p.relative_to(R)))
subprocess.run(['git','add','-f','--',*paths],cwd=R,check=True)
print(json.dumps(dict(passed=True,static_preparation_files=len(paths),live_output_staged=False,benchmark_complete=False)))
