# SPDX-License-Identifier: MIT
"""Retain preparation and immutable observations; leave live output untracked."""
import hashlib
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
D=ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=read(H/'window-plan.json')
checkpoint=read(H/'active-checkpoint.json')
assert checkpoint['passed'] and checkpoint['plan_sha256']==sha(H/'window-plan.json')
for name,path in plan['local_inputs'].items():
    source=ROOT/path
    assert sha(source)==plan['staged_sha256'][name] and source.stat().st_size==plan['staged_sizes'][name],name
for name,wanted in plan['source_sha256'].items():
    assert sha(ROOT/name)==wanted,name
for name,wanted in plan['analysis_source_sha256'].items():
    assert sha(ROOT/name)==wanted,name
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
                   ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:
    assert sha(H/name)==plan[field],name
assert checkpoint['remote_supervisor_identity_verified'] and checkpoint['local_launch_child_verified_live']
done=len(checkpoint['completed_commands'])
assert 2<=done<8
assert checkpoint['completed_commands']==[dict(actual_exit_code=0,case=s['name'],event='case_complete',index=i)for i,s in enumerate(plan['case_specs'][:done])]
assert checkpoint['full_context_performance_complete'] is False
allowed={'.py','.json','.sha256','.log','.stdout','.stderr'}
selected=[]
for p in H.iterdir():
    if p.is_file() and p.suffix in allowed and not p.name.endswith('.raw.json'):
        if p.name in ('retention-checkpoint.json','commit-paths.json') or p.name.startswith(('actual-window','lie-q8-cu-mode-model256k-')):
            continue
        selected.append(p)
for name in ('method-thermal','method-r2-thermal','freeze-method-thermal','method-first-executed','postprocessing-first-executed'):
    selected.extend(p for p in(H/name).iterdir()if p.is_file()and p.suffix in allowed)
inventory=[]
for source in sorted(set(selected)):
    raw=source.read_bytes();assert len(raw)<512*1024 and b'\0'not in raw,source
    text=raw.decode();chosen=source
    failed_python=source.name in ('prepare-method-first-attempt.py','prepare-method-second-attempt.py')
    if failed_python or text.endswith('\n\n') or any(line.rstrip()!=line for line in text.splitlines()):
        chosen=source.with_name(source.name+'.raw.json')
        chosen.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(source.relative_to(ROOT)),
            sha256=sha(source),utf8=text,unchanged_frozen_source=True),indent=2)+'\n')
        assert read(chosen)['utf8'].encode()==raw
    inventory.append(dict(path=str(chosen.relative_to(ROOT)),bytes=chosen.stat().st_size,sha256=sha(chosen)))
docs=[ROOT/'README.md',ROOT/'docs/PROGRESS.md',ROOT/'docs/COORDINATION.md',
    ROOT/'docs/development/REFACTORING-ROADMAP-2026-10-14.md',H.parent/'CURRENT.json',
    ROOT/'third_party/gufo/qwen-q8-cu-mode.json',
    ROOT/'docs/development/validation/qwen-q8-cu-mode-model256k-r746-2026-11-05-pending.json',
    D/'LATEST-EXPERIMENT-TESTS.md',D/'Q8-CU-MODE-MODEL256K-R746-PLAN.md']
for doc in docs:
    assert doc.exists()
    if doc.suffix=='.md':
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if 'Q8-CU-MODE'in link:assert(doc.parent/link.split('#')[0]).is_file(),(doc,link)
state=read(H.parent/'CURRENT.json')
assert state['active_window']['plan_sha256']==sha(H/'window-plan.json')
assert state['latest_actual_model_result']['label']=='R745-r2'
assert state['selected_build']=='build/attention-tagged-normal-r718'
assert state['owned_gpu_work_remaining'] and state['owned_GPU_work_remaining']
assert read(docs[6])==checkpoint
retention=dict(passed=True,paths=inventory,text_files=len(inventory),retained_bytes=sum(x['bytes']for x in inventory),
    live_transcripts_excluded=True,frozen_inputs_unchanged=True,binaries_or_raw_arrays_in_Git=False,
    performance_test_complete=False,live_scope_checkpoint_only=True)
(H/'retention-checkpoint.json').write_text(json.dumps(retention,indent=2)+'\n')
paths=sorted(set([x['path']for x in inventory]+[str(x.relative_to(ROOT))for x in docs]+
    [str((H/'retention-checkpoint.json').relative_to(ROOT)),str((H/'commit-paths.json').relative_to(ROOT))]))
(H/'commit-paths.json').write_text(json.dumps(paths,indent=2)+'\n')
print(json.dumps({k:v for k,v in retention.items()if k!='paths'}))
