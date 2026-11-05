# SPDX-License-Identifier: MIT
"""Retain every model output/timing and exact closed text;keep raw traces local."""
import hashlib
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent;ROOT=H.parents[2]
D=ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');run=H/p['label'];x=read(H/'result.json')
assert sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()==x['plan_sha256']
assert x['passed'] and x['full_context_tested'] and x['exact_CPU_replay']
assert x['integer_time_publication_verified'] and x['external_retirement_passed']
assert x['all768_unprofiled_samples_retained'] and len(x['per_context'])==128 and len(x['context_orders'])==256
assert sha(run/'strong-closure.json')==x['strong_sha256']
assert sha(run/'release.json')==x['release_sha256']
review=read(run/'independent-review.json');assert review['passed']
outputs=[]
for index,case in enumerate(review['runs'],2):
    assert len(case['points'])==128
    source=run/(str(index)+'-'+case['case']+'.jsonl')
    source_digest=sha(source)
    for point in case['points']:
        ids=point['native_output_ids']
        assert len(ids)==128 and all(type(v)is int and v>=0 for v in ids)
        outputs.append(dict(case=case['case'],candidate=case['candidate'],context=point['context'],
            output_ids=ids,source=str(source.relative_to(ROOT)),source_sha256=source_digest))
assert len(outputs)==768
witness=H/'native-output-streams.jsonl'
witness.write_text(''.join(json.dumps(row,separators=(',',':'))+'\n'for row in outputs))
assert [json.loads(line)for line in witness.read_text().splitlines()]==outputs
allowed={'.py','.json','.jsonl','.sha256','.log','.stdout','.stderr','.csv','.xml'}
binary={'.o','.a','.so','.hsaco','.bin','.gz','.zst','.tar','.pyc'}
ignored={'retention.json','commit-paths.json','closed-retention.json','closed-commit-paths.json'}
inventory={};omitted=[]
for path in sorted(H.rglob('*')):
    if not path.is_file()or path.is_symlink()or '__pycache__'in path.parts or path.name in ignored:continue
    # This process cannot seal a wrapper log that the parent writes at exit.
    # Keep those raw logs locally;the completed first attempt is copied above
    # this exclusion boundary,and the final independent checker runs afterward.
    if any(part.startswith('closed-retention')for part in path.relative_to(H).parts):continue
    if path.name.endswith('.raw.json'):continue
    if path.suffix not in allowed|binary:continue
    in_run=path.is_relative_to(run)
    raw_sample=in_run and (path.name in ('tokens.json','reference-frontiers.json','independent-review.json')or
        path.name.endswith('-case-review.json')or path.suffix=='.csv'or
        path.suffix=='.jsonl'and path.name!='keeper-progress.jsonl'or
        len(path.relative_to(run).parts)>1)
    if raw_sample or path.suffix in binary or path.stat().st_size>4*1024**2:
        omitted.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path),
            retained_locally=True,raw_sample_or_trace=raw_sample))
        continue
    raw=path.read_bytes();assert b'\0'not in raw,path
    text=raw.decode();chosen=path
    if text.endswith('\n\n')or any(line.rstrip()!=line for line in text.splitlines()):
        chosen=path.with_name(path.name+'.raw.json')
        envelope=dict(schema='lie.frozen-text.v1',original_path=str(path.relative_to(ROOT)),
            sha256=sha(path),utf8=text,unchanged_frozen_source=True)
        if chosen.exists():
            assert read(chosen)==envelope
        else:chosen.write_text(json.dumps(envelope,indent=2)+'\n')
        assert read(chosen)['utf8'].encode()==raw
    inventory[str(chosen.relative_to(ROOT))]=dict(path=str(chosen.relative_to(ROOT)),
        bytes=chosen.stat().st_size,sha256=sha(chosen))
assert str(witness.relative_to(ROOT))in inventory
record=ROOT/'docs/development/validation/qwen-q8-cu-mode-model256k-r746-2026-11-05.json'
assert read(record)==x
state=read(H.parent/'CURRENT.json')
assert state['latest_release']['release_sha256']==x['release_sha256']
assert state['latest_actual_model_result']['source_result_sha256']==sha(H/'result.json')
assert not state['owned_gpu_work_remaining'] and not state['owned_GPU_work_remaining']
assert state['selected_build']=='build/attention-tagged-normal-r718'
provenance=ROOT/'third_party/gufo/qwen-q8-cu-mode.json'
assert read(provenance)['model_qualification_sha256']==sha(record)
docs=[ROOT/'README.md',ROOT/'docs/PROGRESS.md',ROOT/'docs/COORDINATION.md',
    ROOT/'docs/development/REFACTORING-ROADMAP-2026-10-14.md',record,provenance,H.parent/'CURRENT.json',
    D/'README.md',D/'LATEST-EXPERIMENT-TESTS.md',D/'SSM-CU-MODE-PREPARATION-R747.md']
docs.extend(sorted(D.glob('Q8-CU-MODE-MODEL256K-R746*')))
for doc in docs:
    assert doc.is_file(),doc
    if doc.suffix=='.md':
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if 'Q8-CU-MODE'in link and '://'not in link:assert(doc.parent/link.split('#')[0]).is_file(),(doc,link)
retention=dict(passed=True,paths=list(inventory.values()),
    retained_text_files=len(inventory),retained_text_bytes=sum(z['bytes']for z in inventory.values()),
    all768_complete_output_vectors_retained=True,output_vector_sha256=sha(witness),
    all768_phase_time_samples_and128_contexts_retained=True,
    source_artifact_hashes_verified=x['artifact_hashes_verified'],
    full_review_and_raw_trace_retained_locally=omitted,raw_deleted=False,
    original_frozen_text_unchanged=True,binaries_objects_images_archives_in_Git=False,
    mutable_parent_thermal_logs_excluded=True,first_inventory_failure_preserved=True,
    numerical_or_workload_source_changed=False,new_GPU_work=False,goal_complete=False)
(H/'closed-retention.json').write_text(json.dumps(retention,indent=2)+'\n')
paths=sorted(set(list(inventory)+[str(z.relative_to(ROOT))for z in docs]+
    [str((H/'closed-retention.json').relative_to(ROOT)),str((H/'closed-commit-paths.json').relative_to(ROOT))]))
(H/'closed-commit-paths.json').write_text(json.dumps(paths,indent=2)+'\n')
print(json.dumps({k:v for k,v in retention.items()if k not in ('paths','full_review_and_raw_trace_retained_locally')}))
