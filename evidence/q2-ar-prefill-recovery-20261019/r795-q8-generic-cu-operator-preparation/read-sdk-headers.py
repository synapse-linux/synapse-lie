# SPDX-License-Identifier: MIT
"""Read a bounded SDK header closure; no remote compile, GPU API or installation."""
from pathlib import Path
import base64,hashlib,json,subprocess
H=Path(__file__).resolve().parent
source=r'''import base64,hashlib,json,re
from pathlib import Path
base=Path('/opt/rocm/include');root=base.resolve();queue=[Path('hip/hip_runtime.h'),Path('hsa/hsa_ven_amd_loader.h')]
files={};unresolved=set();total=0
pattern=re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]',re.M)
while queue:
 relative=queue.pop(0)
 if str(relative)in files:continue
 path=base/relative;actual=path.resolve()
 assert actual.is_relative_to(root),('Header escapes SDK include root',str(relative),str(actual))
 raw=path.read_bytes();assert len(raw)<2*1024**2;total+=len(raw)
 assert total<=16*1024**2 and len(files)<1024
 text=raw.decode();files[str(relative)]={'base64':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
 for name in pattern.findall(text):
  target=Path(name)
  if target.is_absolute():unresolved.add(name);continue
  candidates=[relative.parent/target,target]
  found=False
  for candidate in candidates:
   p=base/candidate
   if p.is_file():
    resolved=p.resolve();assert resolved.is_relative_to(root),('Nested SDK header escape',name,str(resolved))
    canonical=resolved.relative_to(root)
    if str(canonical)not in files:queue.append(canonical)
    found=True;break
  if not found:unresolved.add(name)
print(json.dumps(dict(files=files,include_root=str(base),resolved_include_root=str(root),bytes=total,
 unresolved_external_includes=sorted(unresolved),remote_compile=False,GPU_API_calls=False,
 boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())))
'''
compile(source,'bounded-sdk-header-read','exec')
r=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],input=source.encode(),capture_output=True,timeout=60)
(H/'sdk-header-read-exit.json').write_text(json.dumps(dict(actual_exit_code=r.returncode,stderr=r.stderr.decode(),read_only=True))+'\n')
assert r.returncode==0,r.stderr.decode();d=json.loads(r.stdout);files=d.pop('files');destination=H/'sdk-headers';destination.mkdir(exist_ok=False)
for name,row in files.items():
 rel=Path(name);assert not rel.is_absolute()and '..'not in rel.parts
 raw=base64.b64decode(row.pop('base64'),validate=True)
 assert len(raw)==row['bytes']and hashlib.sha256(raw).hexdigest()==row['sha256']
 p=destination/rel;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb')as f:f.write(raw)
d.update(passed=True,files=files,dependency_installation=False)
with(H/'sdk-header-manifest.json').open('x')as f:json.dump(d,f,indent=2);f.write('\n')
print(json.dumps(dict(passed=True,headers=len(files),bytes=d['bytes'],read_only=True,remote_compile=False,GPU_API_calls=False)))
