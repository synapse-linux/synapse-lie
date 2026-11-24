# SPDX-License-Identifier: MIT
"""Retain source/CPU/build-export evidence,excluding archives and binaries."""
import hashlib
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent;ROOT=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
x=read(H/'build-preparation-result.json')
assert x['passed'] and not x['actual_HIP_configure_or_build']
assert x['CPU_isolated_workspace']['actual_exit_codes']==[0]*5
for name,want in x['source_sha256'].items():assert sha(ROOT/name)==want,name
assert sha(H/'build-ssm.py')==x['build_driver_sha256']
assert sha(H/'masked-build-workspace.tar.gz')==x['export']['package_sha256']
assert sha(H/'masked-build-inputs.json')==x['export']['inventory_sha256']
original=read(H/'build-input-first-executed/masked-build-export.json')
assert sha(H/'build-input-first-executed/masked-build-workspace.tar.gz')==original['package_sha256']
old=read(ROOT/'docs/development/validation/qwen-ssm-cu-mode-qualification-preparation-r747-2026-11-05.json')
for name,want in old['implementation_sha256'].items():
    if name.endswith('.py'):assert sha(ROOT/name)==want,name
selected={p for p in H.iterdir()if p.is_file()and(p.name.startswith(('build-','masked-build-','prepare-masked-build.')))}
selected={p for p in selected if p.suffix in ('.py','.json','.txt')and p.name not in ('build-preparation-retention.json','build-preparation-commit-paths.json')}
for directory in ('build-audit-CPU-thermal','masked-export-CPU-thermal','masked-export-CPU-thermal-r2',
    'build-input-CPU-thermal-r1','build-input-CPU-thermal-r2','build-record-CPU-thermal','build-input-first-executed'):
    selected|={p for p in(H/directory).iterdir()if p.is_file()and p.suffix in ('.py','.json','.log','.jsonl')}
inventory=[]
for source in sorted(selected):
    raw=source.read_bytes();assert len(raw)<512*1024 and b'\0'not in raw,source
    text=raw.decode();chosen=source
    if text.endswith('\n\n')or any(line.rstrip()!=line for line in text.splitlines()):
        chosen=source.with_name(source.name+'.raw.json')
        chosen.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(source.relative_to(ROOT)),
            sha256=sha(source),utf8=text,unchanged_frozen_source=True),indent=2)+'\n')
        assert read(chosen)['utf8'].encode()==raw
    inventory.append(dict(path=str(chosen.relative_to(ROOT)),bytes=chosen.stat().st_size,sha256=sha(chosen)))
record=ROOT/'docs/development/validation/qwen-ssm-cu-mode-build-preparation-r747-2026-11-05.json'
assert read(record)==x
provenance=read(ROOT/'third_party/gufo/qwen-ssm-cu-mode.json')
assert provenance['masked_build_preparation']['sha256']==sha(record)
D=ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
for doc in (D/'SSM-CU-MODE-PREPARATION-R747.md',D/'LATEST-EXPERIMENT-TESTS.md'):
    for link in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
        if '://' not in link:
            assert(doc.parent/link.split('#')[0]).is_file(),(doc,link)
state=read(H.parent/'CURRENT.json')
assert state['active_window']['label']=='lie-q8-cu-mode-model256k-20261105-r746'
assert state['selected_build']=='build/attention-tagged-normal-r718'
retention=dict(passed=True,scope='Local-only SSM build preparation',paths=inventory,
    text_files=len(inventory),retained_bytes=sum(x['bytes']for x in inventory),
    initial_export_failure_preserved=True,old_qualifier_test_sources_unchanged=True,
    source_export_replayed=True,actual_HIP_compilation=False,GPU_tested=False,
    frozen_R746_sources_unchanged=True,binaries_archives_images_in_Git=False,
    normal_default_changed=False,future_grant=False)
(H/'build-preparation-retention.json').write_text(json.dumps(retention,indent=2)+'\n')
base=read(H/'qualification-commit-paths.json')+read(H.parent/'r746-q8-cu-mode-model256k/commit-paths.json')
paths=sorted(set(base+[r['path']for r in inventory]+list(x['source_sha256'])+
    [str(record.relative_to(ROOT)),str((H/'build-preparation-retention.json').relative_to(ROOT)),
     str((H/'build-preparation-commit-paths.json').relative_to(ROOT))]))
(H/'build-preparation-commit-paths.json').write_text(json.dumps(paths,indent=2)+'\n')
print(json.dumps({k:v for k,v in retention.items()if k!='paths'}))
