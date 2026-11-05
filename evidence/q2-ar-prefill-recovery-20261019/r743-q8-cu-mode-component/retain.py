# SPDX-License-Identifier: MIT
"""Retain bounded text evidence; keep objects,images,archives and raw arrays out of Git."""
import hashlib
import json
from pathlib import Path
import re

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
B = H.parent / 'r742-q8-cu-mode-build'
M = H.parent / 'r744-q8-cu-mode-model-build'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
selected = []
for h, plan_name, thermal_names in (
    (B,'masked-build-plan.json',('method-thermal','mode-audit-thermal')),
    (M,'masked-build-plan.json',('method-thermal',)),
    (H,'window-plan.json',('method-thermal','publication-thermal')),
):
    plan=read(h/plan_name)
    selected.extend(p for p in h.iterdir() if p.is_file() and
        p.suffix in ('.py','.json','.jsonl','.sha256','.log','.stdout','.stderr') and
        p.name not in ('retention.json','commit-paths.json') and not p.name.endswith('.raw.json'))
    for folder in thermal_names:
        selected.extend(p for p in (h/folder).iterdir() if p.is_file())
    run=h/plan['label']
    selected.extend(p for p in run.iterdir() if p.is_file() and p.suffix in ('.py','.json','.log'))
    if h!=H:
        workspace=run/'workspace'
        selected.extend(p for p in workspace.iterdir() if p.is_file() and
            p.suffix in ('.json','.py','.stdout','.stderr','.xml'))
        for name in ('client-build/compile_commands.json','client-build/Testing/Temporary/LastTest.log',
                     'numerical-build/compile_commands.json','numerical-build/q8-subwave-pairs-body.inc',
                     'numerical-build/q8-subwave-pairs-materialize.inc','numerical-build/q8-subwave-pairs-proof.json',
                     'numerical-build/q8-native-materialize.inc','numerical-build/q8-cu-mode-composition.json',
                     'build/model/host/compile_commands.json','build/model/host/Testing/Temporary/LastTest.log'):
            p=workspace/name
            if p.is_file():selected.append(p)
        for role in ('parent','candidate'):
            selected.extend(p for name in ('target-ISA.txt','notes.txt') if (p:=workspace/'numerical-images'/role/name).is_file())
    else:
        selected.extend(p for p in (run/'numerical').iterdir() if p.is_file() and
            p.suffix in ('.json','.jsonl','.log'))
inventory=[]
for p in sorted(set(selected)):
    raw=p.read_bytes()
    assert len(raw)<512*1024 and b'\0' not in raw,p
    text=raw.decode()
    chosen=p
    if text.endswith('\n\n') or any(line.rstrip()!=line for line in text.splitlines()):
        chosen=p.with_name(p.name+'.raw.json')
        chosen.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(p.relative_to(ROOT)),
            sha256=sha(p),utf8=text,unchanged_frozen_source=True),indent=2)+'\n')
    inventory.append(dict(path=str(chosen.relative_to(ROOT)),bytes=chosen.stat().st_size,sha256=sha(chosen)))
documents=[ROOT/'README.md',ROOT/'docs/PROGRESS.md',ROOT/'docs/COORDINATION.md',
    ROOT/'docs/development/REFACTORING-ROADMAP-2026-10-14.md',
    ROOT/'third_party/gufo/qwen-q8-cu-mode.json',H.parent/'CURRENT.json',
    ROOT/'docs/development/validation/qwen-q8-cu-mode-component-r743-2026-11-05.json',
    ROOT/'docs/development/validation/qwen-q8-cu-mode-r742-2026-11-05.json',
    ROOT/'docs/development/validation/qwen-q8-cu-mode-r744-2026-11-05.json']
D=ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
documents.extend(D/name for name in ('README.md','LATEST-EXPERIMENT-TESTS.md',
    'Q8-CU-MODE-COMPONENT-R743.md','Q8-CU-MODE-COMPONENT-R743-SAMPLES.csv'))
for doc in documents:
    assert doc.is_file()
    if doc.suffix=='.md':
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if 'Q8-SUBWAVE-PAIRS' in target or 'Q8-CU-MODE' in target:
                assert (doc.parent/target).is_file(),(doc,target)
(H/'retention.json').write_text(json.dumps(dict(passed=True,paths=inventory,
    retained_text_bytes=sum(x['bytes'] for x in inventory),
    binaries_objects_images_archives_raw_arrays_in_Git=False,
    original_frozen_files_unchanged=True,deleted_files=[]),indent=2)+'\n')
source_paths=[p for p in (ROOT/'tools/qualification').glob('*cu-mode*') if p.is_file()]
source_paths += [ROOT/'tools/qualification/q8-k-row-pairs-gpu.cpp',ROOT/'tools/qualification/q8_subwave_pairs_component/CMakeLists.txt',ROOT/'tools/qualification/test-q8-subwave-qualifier-cli.py']
source_paths += [ROOT/'tools/qualification'/folder/'CMakeLists.txt' for folder in ('q8_cu_mode','q8_cu_mode_component','q8_cu_mode_model')]
paths=[x['path'] for x in inventory]+[str(p.relative_to(ROOT)) for p in documents+source_paths]+[
    str((H/'retention.json').relative_to(ROOT)),str((H/'commit-paths.json').relative_to(ROOT))]
(H/'commit-paths.json').write_text(json.dumps(sorted(set(paths)),indent=2)+'\n')
print(json.dumps(dict(passed=True,text_files=len(inventory),retained_bytes=sum(x['bytes'] for x in inventory),commit_paths=len(set(paths)))))
