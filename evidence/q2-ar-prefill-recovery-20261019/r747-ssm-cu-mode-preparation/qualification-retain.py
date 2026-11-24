# SPDX-License-Identifier: MIT
"""Retain the tested qualifier preparation and its failed first control."""
import hashlib
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
record=ROOT/'docs/development/validation/qwen-ssm-cu-mode-qualification-preparation-r747-2026-11-05.json'
x=read(record);assert x['passed'] and x['CPU_unittest_methods']==26 and not x['GPU_tested']
assert sha(ROOT/x['native_archive_dependencies']['path'])==x['native_archive_dependencies']['sha256']
for path,want in x['implementation_sha256'].items():assert sha(ROOT/path)==want,path
proof=x['source_composition']
for name,want in proof['source_sha256'].items():assert sha(ROOT/'tools/qualification'/name)==want,name
for name,want in proof['generated_sha256'].items():assert sha(H/'qualification-generated'/name)==want,name
assert read(H/'qualification-thermal-r1/result.json')['exit_code']==1
assert read(H/'qualification-thermal-r2/result.json')['exit_code']==0
selected=set(H.glob('qualification-*.py'))|set(H.glob('qualification-*.json'))
selected={p for p in selected if p.name not in ('qualification-retention.json','qualification-commit-paths.json')}
selected|=set(H.glob('*-qualification.stdout'))|set(H.glob('*-qualification.stderr'))
for folder in ('qualification-thermal-r1','qualification-thermal-r2','qualification-first-executed'):
    selected|={p for p in (H/folder).iterdir()if p.is_file()}
selected.add(H/'qualification-generated/qualification-composition.json')
allowed={'.py','.json','.stdout','.stderr','.log','.jsonl'}
inventory=[]
for source in sorted(selected):
    assert source.suffix in allowed,source
    raw=source.read_bytes();assert len(raw)<512*1024 and b'\0'not in raw,source
    text=raw.decode();chosen=source
    if text.endswith('\n\n')or any(line.rstrip()!=line for line in text.splitlines()):
        chosen=source.with_name(source.name+'.raw.json')
        chosen.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(source.relative_to(ROOT)),
            sha256=sha(source),utf8=text,unchanged_frozen_source=True),indent=2)+'\n')
        assert read(chosen)['utf8'].encode()==raw
    inventory.append(dict(path=str(chosen.relative_to(ROOT)),bytes=chosen.stat().st_size,sha256=sha(chosen)))
docs=[ROOT/'README.md',ROOT/'docs/PROGRESS.md',ROOT/'docs/COORDINATION.md',
    ROOT/'docs/development/REFACTORING-ROADMAP-2026-10-14.md',record,
    ROOT/'third_party/gufo/qwen-ssm-cu-mode.json',H.parent/'CURRENT.json']
D=ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
docs.extend([D/'SSM-CU-MODE-PREPARATION-R747.md',D/'LATEST-EXPERIMENT-TESTS.md'])
for path in docs:
    assert path.exists()
    if path.suffix=='.md':
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if any(key in link for key in ('SSM-CU-MODE','ssm-cu-mode-qualification')):
                assert(path.parent/link).is_file(),(path,link)
provenance=read(ROOT/'third_party/gufo/qwen-ssm-cu-mode.json')
assert provenance['qualification_harness']['sha256']==sha(record)
state=read(H.parent/'CURRENT.json')
assert state['active_window']['label']=='lie-q8-cu-mode-model256k-20261105-r746'
assert state['latest_prefill_CPU_preparation']['qualification_harness']['passed']
assert state['selected_build']=='build/attention-tagged-normal-r718'
retention=dict(passed=True,paths=inventory,text_files=len(inventory),retained_bytes=sum(x['bytes']for x in inventory),
    actual_CPU_test_methods=26,first_failure_preserved=True,
    GPU_tested=False,native_numerics_recompiled=False,binaries_or_raw_arrays_in_Git=False,
    generated_numerical_body_copy_in_Git=False,frozen_R746_unchanged=True,normal_default_changed=False)
(H/'qualification-retention.json').write_text(json.dumps(retention,indent=2)+'\n')
base=read(H/'commit-paths.json')+read(H.parent/'r746-q8-cu-mode-model256k/commit-paths.json')
paths=sorted(set(base+[z['path']for z in inventory]+[str(p.relative_to(ROOT))for p in docs]+
    list(x['implementation_sha256'])+[str((H/'qualification-retention.json').relative_to(ROOT)),
    str((H/'qualification-commit-paths.json').relative_to(ROOT))]))
(H/'qualification-commit-paths.json').write_text(json.dumps(paths,indent=2)+'\n')
print(json.dumps({k:v for k,v in retention.items()if k!='paths'}))
