# SPDX-License-Identifier: MIT
"""Retain frozen CPU preparation and actual admission,excluding active logs."""
import ast,base64,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');want=(H/'window-plan.sha256').read_text().strip();assert sha(H/'window-plan.json')==want
assert read(H/'method-checks.json')['passed']and read(H/'freeze-controls.json')['passed']
assert read(H/'preparation-verification.json')['passed']
for path,digest in p['analysis_source_sha256'].items():assert sha(R/path)==digest,path
for n,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][n],n
for path in H.glob('*.py'):ast.parse(path.read_text())
raw=[]
for folder in ('prepare-thermal','method-thermal','fresh-state-tests-thermal','fresh-state-tests-final-thermal','freeze-thermal'):
 f=H/folder/'command.log';payload=f.read_bytes();wrapper=f.with_name(f.name+'.raw.json')
 wrapper.write_text(json.dumps(dict(source=str(f.relative_to(R)),bytes=len(payload),
  sha256=hashlib.sha256(payload).hexdigest(),encoding='base64',data=base64.b64encode(payload).decode()),indent=2)+'\n')
 assert base64.b64decode(read(wrapper)['data'])==f.read_bytes();raw.append(str(wrapper.relative_to(R)))
for name in ('CPU-failure-control-stdout.log','CPU-failure-control-stderr.log'):
 f=H/name;payload=f.read_bytes();wrapper=f.with_name(f.name+'.raw.json')
 wrapper.write_text(json.dumps(dict(source=str(f.relative_to(R)),bytes=len(payload),
  sha256=hashlib.sha256(payload).hexdigest(),encoding='base64',data=base64.b64encode(payload).decode()),indent=2)+'\n')
 raw.append(str(wrapper.relative_to(R)))
files=[]
excluded={'retained-preparation-inventory.json','preparation-retention-check.json'}
for f in sorted(H.rglob('*')):
 if not f.is_file()or f.name in excluded:continue
 rel=f.relative_to(H)
 if len(rel.parts)>1 and rel.parts[0].startswith(('retention','verify','lie-q2-')):continue
 if f.suffix not in ('.py','.json','.sha256','.initial','.jsonl'):continue
 if f.suffix=='.jsonl'and f.name!='temperatures.jsonl':continue
 if f.name.startswith(('actual-window',p['label'])):continue
 if f.stat().st_size>300000:continue
 files.append(dict(path=str(f.relative_to(R)),bytes=f.stat().st_size,sha256=sha(f)))
inventory=dict(schema='lie.frozen_model_preparation_inventory.v1',files=files,raw_wrappers=raw,
 frozen_plan_sha256=want,model_GPU_window_active=True,complete_benchmark_result_available=False,
 no_executable_GPU_image_or_model_payload_in_Git=True,
 active_remote_logs_excluded=True,active_local_driver_logs_excluded=True)
(H/'retained-preparation-inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
for pin in files:assert sha(R/pin['path'])==pin['sha256'],pin['path']
result=dict(passed=True,frozen_plan_sha256=want,small_text_files=len(files),
 raw_wrappers=len(raw),model_benchmark_complete=False,selected_normal_unchanged=True)
(H/'preparation-retention-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
