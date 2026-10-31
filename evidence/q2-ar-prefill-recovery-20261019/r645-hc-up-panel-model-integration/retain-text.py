# SPDX-License-Identifier: MIT
"""Retain original text/failures without trimming; keep binary images local."""
import base64,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
records=[];binaries=[]
skip={'retained-text-inventory.json','retention-check.json'}
for p in sorted(H.rglob('*')):
 if not p.is_file()or p.name in skip or p.name.endswith('.raw.json'):continue
 if p.suffix=='.hsaco':
  binaries.append(dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,added_to_Git=False));continue
 if p.suffix not in ('.py','.log','.json','.jsonl','.xml','.c','.cpp','.h'):raise AssertionError(p)
 raw=p.read_bytes();raw.decode('utf8')
 check=subprocess.run(['git','diff','--no-index','--check','--','/dev/null',str(p)],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 assert check.returncode in (0,1,2,3)
 stored=p;wrapped=bool(check.stdout or check.stderr)
 if wrapped:
  stored=p.with_name(p.name+'.raw.json')
  wrapper=dict(schema='lie.exact-text-bytes.v1',path=str(p.relative_to(R)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
  stored.write_text(json.dumps(wrapper,indent=2)+'\n')
  assert base64.b64decode(json.loads(stored.read_text())['base64'],validate=True)==raw
 records.append(dict(source_path=str(p.relative_to(R)),path=str(stored.relative_to(R)),bytes=len(raw),source_sha256=hashlib.sha256(raw).hexdigest(),wrapped=wrapped))
(H/'retained-text-inventory.json').write_text(json.dumps(dict(passed=True,GPU_used=False,
 text_files=records,local_numerical_objects=binaries,actual_failed_exits_retained=True,
 original_model_or_GPU_performance_claimed=False),indent=2)+'\n')
source=json.loads((H/'integration-verification.json').read_text())['source_sha256']
paths=[x['path']for x in records]+[str((H/'retained-text-inventory.json').relative_to(R))]
paths+=list(source)
paths+=['README.md','docs/PROGRESS.md','docs/reference/ABI.md','docs/development/REFACTORING-ROADMAP-2026-10-14.md',
 'docs/development/validation/qwen-hc-up-panel-model-integration-r645-2026-10-31.json',
 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-MODEL-INTEGRATION-R645.md',
 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md',
 'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json']
paths=list(dict.fromkeys(paths));assert all((R/p).is_file() and not p.endswith(('.o','.hsaco','.a'))for p in paths)
Path('/tmp/lie-r645-stage-paths').write_bytes(b''.join(p.encode()+b'\0'for p in paths))
print(json.dumps(dict(passed=True,text_records=len(records),wrapped=sum(r['wrapped']for r in records),local_images=len(binaries),stage_paths=len(paths))))
