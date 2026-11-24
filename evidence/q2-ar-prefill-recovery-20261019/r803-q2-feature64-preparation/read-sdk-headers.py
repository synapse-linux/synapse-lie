# SPDX-License-Identifier: MIT
"""Bounded read-only installed HIP header intake; never stage or load a GPU."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
prior = H.parent / 'r795-q8-generic-cu-operator-preparation'
known = json.loads((prior / 'sdk-header-manifest.json').read_bytes())['files']
remote = r'''import base64,hashlib,json,os,re
from pathlib import Path,PurePosixPath
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
root=Path('/opt/rocm/include').resolve();known=KNOWN
pending=['hip/hip_fp16.h'];seen=set();files={};conditional_or_system=[];total=0
while pending:
 name=pending.pop()
 if name in seen:continue
 assert len(seen)<128 and not PurePosixPath(name).is_absolute() and '..'not in PurePosixPath(name).parts
 seen.add(name);path=(root/name).resolve()
 assert path.is_relative_to(root)
 if not path.is_file():conditional_or_system.append(name);continue
 assert path.stat().st_size<=1024**2
 raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
 if name in known:
  assert digest==known[name]['sha256'];continue
 total+=len(raw);assert total<=8*1024**2
 files[name]=dict(bytes=len(raw),sha256=digest,data=base64.b64encode(raw).decode())
 for dep in re.findall(r'^\s*#\s*include\s*[<"]([^>"\n]+)[>"]',raw.decode(),re.M):
  assert not PurePosixPath(dep).is_absolute()and'..'not in PurePosixPath(dep).parts
  if dep.startswith(('hip/','hsa/')):pending.append(dep)
  else:
   local=str(PurePosixPath(name).parent/dep)
   if(root/local).is_file():pending.append(local)
   else:conditional_or_system.append(dep)
print(json.dumps(dict(read_only=True,new_GPU_work=False,root=str(root),files=files,
 expanded_bytes=total,conditional_or_system_includes=sorted(set(conditional_or_system)))))
'''.replace('KNOWN', repr(known))
command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
    'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
child = subprocess.run(command, input=remote.encode(), capture_output=True, timeout=45)
(H / 'sdk-header-intake.stderr').write_bytes(child.stderr)
assert child.returncode == 0, child.stderr.decode(errors='replace')
result = json.loads(child.stdout)
for name, record in result['files'].items():
    raw = base64.b64decode(record.pop('data'), validate=True)
    assert len(raw) == record['bytes'] and hashlib.sha256(raw).hexdigest() == record['sha256']
    output = H / 'sdk-headers' / name
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        stream.write(raw)
result.update(actual_exit_code=child.returncode, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              prior_manifest_sha256=hashlib.sha256((prior / 'sdk-header-manifest.json').read_bytes()).hexdigest())
(H / 'sdk-header-manifest.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(read_only=True,files=len(result['files']),bytes=result['expanded_bytes'],new_GPU_work=False)))
