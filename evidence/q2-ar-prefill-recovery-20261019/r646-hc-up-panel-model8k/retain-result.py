# SPDX-License-Identifier: MIT
"""Keep exact textual evidence/failures; raw traces/code images stay local."""
import base64,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
records=[];omitted=[]
skip={'retained-text-inventory.json','retention-check.json'}
for p in sorted(H.rglob('*')):
 if not p.is_file()or p.name in skip or p.name.endswith('.raw.json'):continue
 if p.suffix in ('.hsaco','.zst')or p.name.endswith('_kernel_trace.csv'):
  with p.open('rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
  omitted.append(dict(path=str(p.relative_to(R)),sha256=digest,bytes=p.stat().st_size,added_to_Git=False));continue
 if p.suffix not in ('.py','.cpp','.json','.jsonl','.log','.csv','.sha256','.stderr','.txt'):raise AssertionError(p)
 raw=p.read_bytes();raw.decode('utf8')
 check=subprocess.run(['git','diff','--no-index','--check','--','/dev/null',str(p)],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 assert check.returncode in (0,1,2,3)
 stored=p;wrapped=bool(check.stdout or check.stderr)
 if wrapped:
  stored=p.with_name(p.name+'.raw.json');wrapper=dict(schema='lie.exact-text-bytes.v1',path=str(p.relative_to(R)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
  stored.write_text(json.dumps(wrapper,indent=2)+'\n');assert base64.b64decode(json.loads(stored.read_text())['base64'],validate=True)==raw
 records.append(dict(source_path=str(p.relative_to(R)),path=str(stored.relative_to(R)),bytes=len(raw),source_sha256=hashlib.sha256(raw).hexdigest(),wrapped=wrapped))
(H/'retained-text-inventory.json').write_text(json.dumps(dict(passed=True,GPU_used=False,text_files=records,
 local_raw_traces_images_and_archive=omitted,all_original_bytes_retained=True,
 frozen_GPU_workload_or_reviewer_changed=False),indent=2)+'\n')
D='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/'
paths=[r['path']for r in records]+[str((H/'retained-text-inventory.json').relative_to(R)),
 'README.md','docs/COORDINATION.md','docs/PROGRESS.md','docs/development/REFACTORING-ROADMAP-2026-10-14.md',
 'docs/development/validation/qwen-hc-up-panel-model8k-r646-2026-10-31.json',
 D+'HC-UP-PANEL-MODEL8K-R646.md',D+'HC-UP-PANEL-MODEL8K-R646-PLAN.md',D+'HC-UP-PANEL-MODEL8K-R646-SAMPLES.csv',
 D+'LATEST-EXPERIMENT-TESTS.md','evidence/q2-ar-prefill-recovery-20261019/CURRENT.json']
assert len(paths)==len(set(paths)) and all((R/p).is_file()and not p.endswith(('.o','.a','.hsaco','.zst'))for p in paths)
Path('/tmp/lie-r646-stage-paths').write_bytes(b''.join(p.encode()+b'\0'for p in paths))
print(json.dumps(dict(passed=True,text_records=len(records),wrapped=sum(r['wrapped']for r in records),raw_local_files=len(omitted),stage_paths=len(paths))))
