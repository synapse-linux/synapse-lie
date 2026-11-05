# SPDX-License-Identifier: MIT
"""Retain source/host evidence only,including failures;no binary/raw payloads."""
import hashlib
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
D=ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert read(H/'preparation-result.json')['passed'] and read(H/'host-artifact-verification.json')['passed']
allowed={'.py','.json','.stdout','.stderr','.log','.sha256'}
selected=[]
for home in [H,*[p for p in H.iterdir()if p.is_dir()and(p.name.endswith('thermal')or p.name=='audit-first-executed')]]:
    selected.extend(p for p in home.iterdir()if p.is_file()and p.suffix in allowed
        and p.name not in ('extract-native-object.stdout','retention.json','commit-paths.json')
        and not p.name.endswith('.raw.json'))
selected.append(H/'generated/composition.json')
inventory=[]
for source in sorted(set(selected)):
    raw=source.read_bytes();assert len(raw)<512*1024 and b'\0'not in raw,source
    text=raw.decode();chosen=source
    if text.endswith('\n\n')or any(line.rstrip()!=line for line in text.splitlines()):
        chosen=source.with_name(source.name+'.raw.json')
        chosen.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(source.relative_to(ROOT)),
            sha256=sha(source),utf8=text,unchanged_frozen_source=True),indent=2)+'\n')
        assert read(chosen)['utf8'].encode()==raw
    inventory.append(dict(path=str(chosen.relative_to(ROOT)),sha256=sha(chosen),bytes=chosen.stat().st_size))
sources=[ROOT/'tools/qualification'/name for name in ('ssm-cu-mode-compose.py','ssm-cu-mode-probe.hip',
    'ssm-cu-mode-probe.h','test-ssm-cu-mode-compose.py','ssm_cu_mode/CMakeLists.txt')]
docs=[ROOT/'docs/PROGRESS.md',ROOT/'docs/COORDINATION.md',
    ROOT/'docs/development/REFACTORING-ROADMAP-2026-10-14.md',
    ROOT/'docs/development/validation/qwen-ssm-cu-mode-preparation-r747-2026-11-05.json',
    ROOT/'third_party/gufo/qwen-ssm-cu-mode.json',H.parent/'CURRENT.json',
    D/'LATEST-EXPERIMENT-TESTS.md',D/'SSM-CU-MODE-PREPARATION-R747.md']
for path in docs+sources:
    assert path.exists()
    if path.suffix=='.md':
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if 'SSM-CU-MODE'in link or 'Q8-CU-MODE'in link:assert(path.parent/link).is_file(),(path,link)
assert read(docs[3])==read(H/'preparation-result.json')
p=read(ROOT/'third_party/gufo/qwen-ssm-cu-mode.json')
assert p['qualification_sha256']==sha(docs[3]) and not p['default_enabled'] and not p['HIP_compiled']
retention=dict(passed=True,paths=inventory,text_files=len(inventory),retained_bytes=sum(x['bytes']for x in inventory),
    binaries_objects_images_raw_arrays_in_Git=False,generated_numerical_body_copy_in_Git=False,
    original_failures_preserved=True,actual_GPU_qualification_claimed=False,normal_default_changed=False)
(H/'retention.json').write_text(json.dumps(retention,indent=2)+'\n')
other=read(H.parent/'r746-q8-cu-mode-model256k/commit-paths.json')
paths=sorted(set(other+[x['path']for x in inventory]+[str(p.relative_to(ROOT))for p in docs+sources]+
    [str((H/'retention.json').relative_to(ROOT)),str((H/'commit-paths.json').relative_to(ROOT))]))
(H/'commit-paths.json').write_text(json.dumps(paths,indent=2)+'\n')
print(json.dumps({k:v for k,v in retention.items()if k!='paths'}))
