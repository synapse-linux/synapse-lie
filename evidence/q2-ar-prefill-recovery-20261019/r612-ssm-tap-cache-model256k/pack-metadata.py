# SPDX-License-Identifier: MIT
"""Lossless git transport for long repeated full-output qualification metadata."""
import base64,hashlib,json,subprocess,zlib
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
p=json.loads((H/'window-plan.json').read_bytes());run=H/p['label']
added=subprocess.check_output(['git','diff','--cached','--name-only','-z','--diff-filter=A'],cwd=R).split(b'\0')
files=[];removed=[]
for name in added:
 if not name:continue
 path=R/name.decode()
 if not path.is_relative_to(run)or path.suffix!='.json'or path.stat().st_size<50000:continue
 raw=path.read_bytes();packed=zlib.compress(raw,3);assert zlib.decompress(packed)==raw
 files.append(dict(original=str(path.relative_to(H)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),compression='zlib',encoding='base64',base64=base64.b64encode(packed).decode()))
 removed.append(str(path.relative_to(R)))
assert files
bundle=H/'result-metadata.compressed.raw.json'
bundle.write_text(json.dumps(dict(files=files,original_bytes_unchanged=True,reason='Exact completed case reviews/reference output IDs/observations;lossless compression avoids repeated verbose evidence in git.'),indent=2)+'\n')
x=json.loads((H/'retained-result-inventory.json').read_bytes());by_name={v['original']for v in files}
for row in x['files']:
 if row['original']in by_name:
  row['retained_in_git']=None;row['lossless_git_bundle']=bundle.name
x['lossless_compressed_metadata_files']=len(files)
x['lossless_metadata_bundle']=dict(path=bundle.name,sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),bytes=bundle.stat().st_size)
(H/'retained-result-inventory.json').write_text(json.dumps(x,indent=2)+'\n')
paths=json.loads((H/'stage-result-paths.json').read_bytes());paths=[n for n in paths if n not in removed]
paths.extend([str(bundle.relative_to(R)),str(Path(__file__).resolve().relative_to(R))])
(H/'stage-result-paths.json').write_text(json.dumps(sorted(set(paths)),indent=2)+'\n')
subprocess.run(['git','rm','--cached','--',*removed],cwd=R,check=True,stdout=subprocess.DEVNULL)
subprocess.run(['git','add','-f','--',str(bundle.relative_to(R)),str(Path(__file__).resolve().relative_to(R)),str((H/'retained-result-inventory.json').relative_to(R))],cwd=R,check=True)
print(json.dumps(dict(passed=True,packed_files=len(files),original_bytes=sum(v['bytes']for v in files),packed_transport_bytes=bundle.stat().st_size,raw_artifacts_unchanged=True)))
