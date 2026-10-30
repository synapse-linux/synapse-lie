# SPDX-License-Identifier: MIT
"""Retain immutable method/admission snapshots; exclude all live launcher logs."""
import base64,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
paths=[];items=[];large=[]
exclude={'retained-method-inventory.json','method-stage-paths.json','method-retention-check.json'}
for p in sorted(H.rglob('*')):
 if not p.is_file()or '__pycache__'in p.parts or p.name in exclude or p.name.endswith('.raw.json'):continue
 if 'actual-window-'in p.name or p.name.endswith(('-stdout.log','-stderr.log','-stdout.jsonl','-launch.json')):continue
 if p.suffix not in ('.py','.json','.jsonl','.log','.txt','.sha256','.stderr','.stdout'):continue
 raw=p.read_bytes();digest=hashlib.sha256(raw).hexdigest()
 if len(raw)>120000:
  large.append(dict(path=str(p.relative_to(R)),bytes=len(raw),sha256=digest,retained_locally=True));continue
 target=p;text=raw.decode();lines=text.splitlines()
 if b'\r'in raw or any(x.rstrip(' \t')!=x for x in lines)or(len(lines)>1 and lines[-1]==''):
  target=p.with_name(p.name+'.raw.json')
  target.write_text(json.dumps(dict(schema='lie.raw-artifact.v1',original_path=str(p.relative_to(R)),original_sha256=digest,encoding='base64',bytes=base64.b64encode(raw).decode()),indent=2)+'\n')
 paths.append(str(target.relative_to(R)));items.append(dict(original=str(p.relative_to(R)),retained=str(target.relative_to(R)),sha256=digest,bytes=len(raw)))
for item in items:
 original=(R/item['original']).read_bytes();p=R/item['retained'];actual=p.read_bytes()
 if p.name.endswith('.raw.json'):actual=base64.b64decode(json.loads(actual)['bytes'])
 assert actual==original and hashlib.sha256(original).hexdigest()==item['sha256']
record=dict(raw_bytes_unchanged=True,CPU_method_qualified=True,actual_GPU_admitted=True,model_run_complete=False,
 model_performance_assessed=False,live_launcher_logs_excluded=True,immutable_artifacts=items,large_metadata_retained_locally=large)
(H/'retained-method-inventory.json').write_text(json.dumps(record,indent=2)+'\n');paths.append(str((H/'retained-method-inventory.json').relative_to(R)))
(H/'method-stage-paths.json').write_text(json.dumps(paths,indent=2)+'\n')
(H/'method-retention-check.json').write_text(json.dumps(dict(passed=True,small_artifacts=len(items),large_retained=len(large),raw_bytes_unchanged=True,live_logs_excluded=True,model_result_pending=True))+'\n')
print(json.dumps(dict(passed=True,small_artifacts=len(items),large_retained=len(large),model_result_pending=True)))
