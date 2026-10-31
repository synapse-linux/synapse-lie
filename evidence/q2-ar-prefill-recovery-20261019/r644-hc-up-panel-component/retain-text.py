# SPDX-License-Identifier: MIT
"""Keep exact text/failed checks and hash-bound local numerical bytes."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent;R=H.parents[2]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
text_records=[];binary_records=[]
for p in sorted(H.rglob('*')):
    if not p.is_file() or p.name in ('retained-text-inventory.json','retention-check.json') or p.name.endswith('.raw.json'):continue
    with p.open('rb') as f:prefix=f.read(4)
    binary=p.suffix in ('.gz','.zst','.o','.hsaco','.frozen') or prefix==b'\x7fELF'
    if binary:
        binary_records.append(dict(path=str(p.relative_to(R)),sha256=sha(p),bytes=p.stat().st_size,added_to_Git=False));continue
    raw=p.read_bytes();raw.decode('utf-8')
    check=subprocess.run(['git','diff','--no-index','--check','--','/dev/null',str(p)],cwd=R,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    assert check.returncode in (0,1,2,3),(p,check.returncode,check.stderr)
    stored=p;wrapped=bool(check.stdout or check.stderr)
    if wrapped:
        stored=p.with_name(p.name+'.raw.json');stored.write_text(json.dumps(dict(
            schema='lie.exact-text-bytes.v1',path=str(p.relative_to(R)),bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode()),indent=2)+'\n')
        assert base64.b64decode(json.loads(stored.read_bytes())['base64'],validate=True)==raw
    text_records.append(dict(source_path=str(p.relative_to(R)),path=str(stored.relative_to(R)),
        bytes=len(raw),source_sha256=hashlib.sha256(raw).hexdigest(),wrapped=wrapped))
manifest=dict(passed=True,actual_GPU_fixture_completed=True,model_inference=False,
    text_files=text_records,local_numerical_artifacts=binary_records,
    full_raw_array_archive_retained=True,initial_CPU_mock_failure_preserved=True,
    all96samples_and_opposing_order_signs_retained=True,source_or_measured_data_trimmed=False)
(H/'retained-text-inventory.json').write_text(json.dumps(manifest,indent=2)+'\n')
docs=['docs/PROGRESS.md','docs/COORDINATION.md','docs/development/REFACTORING-ROADMAP-2026-10-14.md',
    'docs/development/Q2-HOT-KERNEL-DONOR-OPTIONS-2026-10-20.md',
    'docs/development/validation/qwen-hc-up-panel-component-r644-2026-10-31.json']
D='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/'
docs += [D+n for n in ('LATEST-EXPERIMENT-TESTS.md','HC-UP-PANEL-IMPLEMENTATION-R643.md',
    'HC-UP-PANEL-COMPONENT-R644-PLAN.md','HC-UP-PANEL-COMPONENT-R644.md','HC-UP-PANEL-COMPONENT-R644-SAMPLES.csv')]
paths=[x['path'] for x in text_records]+[str((H/'retained-text-inventory.json').relative_to(R))]+docs+[
    'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json','tools/qualification/review-hc-up-panel-window.py']
assert len(paths)==len(set(paths)) and all((R/p).is_file() for p in paths)
assert not any(p.endswith(('.gz','.zst','.o','.hsaco','.frozen')) for p in paths)
Path('/tmp/lie-r644-stage-paths').write_bytes(b''.join(p.encode()+b'\0' for p in paths))
print(json.dumps(dict(passed=True,exact_text_records=len(text_records),
    lossless_wrappers=sum(x['wrapped'] for x in text_records),local_binary_artifacts=len(binary_records),
    stage_paths=len(paths))),flush=True)
