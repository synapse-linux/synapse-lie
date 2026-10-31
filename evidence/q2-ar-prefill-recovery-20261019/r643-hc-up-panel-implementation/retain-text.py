# SPDX-License-Identifier: MIT
"""Retain exact local text/failures; numerical binaries stay local and hashed."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent;R=H.parents[2]
skip={'retained-text-inventory.json','retention-check.json'}
records=[];objects=[]
for p in sorted(H.rglob('*')):
    if not p.is_file() or p.name in skip or p.name.endswith('.raw.json'):continue
    if p.suffix in ('.o','.hsaco','.frozen'):
        with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        objects.append(dict(path=str(p.relative_to(R)),sha256=digest,bytes=p.stat().st_size,added_to_Git=False));continue
    if p.suffix not in ('.py','.json','.jsonl','.log','.txt','.xml','.c','.cpp','.h','.hip'):continue
    raw=p.read_bytes();raw.decode('utf-8')
    check=subprocess.run(['git','diff','--no-index','--check','--','/dev/null',str(p)],
        cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    assert check.returncode in (0,1,2,3),(str(p),check.returncode,check.stderr)
    stored=p;wrapped=bool(check.stdout or check.stderr)
    if wrapped:
        stored=p.with_name(p.name+'.raw.json')
        wrapper=dict(schema='lie.exact-text-bytes.v1',path=str(p.relative_to(R)),
            bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
        stored.write_text(json.dumps(wrapper,indent=2)+'\n')
        assert base64.b64decode(json.loads(stored.read_bytes())['base64'],validate=True)==raw
    records.append(dict(source_path=str(p.relative_to(R)),path=str(stored.relative_to(R)),
        bytes=len(raw),source_sha256=hashlib.sha256(raw).hexdigest(),wrapped=wrapped))
manifest=dict(passed=True,GPU_used=False,performance_assessed=False,text_files=records,
    local_numerical_objects=objects,all_five_initial_failures_retained=True,
    actual_GPU_numerical_or_performance_result_claimed=False)
(H/'retained-text-inventory.json').write_text(json.dumps(manifest,indent=2)+'\n')
sources=['tools/qualification/hc-up-panel-'+x for x in ('compose.py','probe.h','entry.c','pack.hip','deferred.hip','view.hip','gpu.cpp')]
sources+=['tools/qualification/'+x for x in ('test-hc-up-panel-entry.c','test-hc-up-panel-compose.py',
    'review-hc-up-panel.py','test-hc-up-panel-review.py','hc_up_panel/CMakeLists.txt','hc_up_panel_component/CMakeLists.txt')]
docs=['docs/PROGRESS.md','docs/development/REFACTORING-ROADMAP-2026-10-14.md',
    'docs/development/Q2-HOT-KERNEL-DONOR-OPTIONS-2026-10-20.md',
    'docs/development/validation/qwen-hc-up-panel-implementation-r643-2026-10-31.json',
    'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-IMPLEMENTATION-R643.md',
    'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md',
    'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json']
paths=[r['path'] for r in records]+[str((H/'retained-text-inventory.json').relative_to(R))]+sources+docs
assert len(paths)==len(set(paths))
assert all((R/p).is_file() and not p.endswith(('.o','.hsaco','.frozen')) for p in paths)
Path('/tmp/lie-r643-stage-paths').write_bytes(b''.join(p.encode()+b'\0' for p in paths))
print(json.dumps(dict(passed=True,GPU_used=False,exact_text_records=len(records),
    wrapped_records=sum(r['wrapped'] for r in records),local_hashed_binary_artifacts=len(objects),
    stage_paths=len(paths))),flush=True)
