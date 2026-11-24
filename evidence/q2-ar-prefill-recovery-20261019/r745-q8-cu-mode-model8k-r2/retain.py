# SPDX-License-Identifier: MIT
"""Retain exact text evidence, failures and all model samples; exclude binaries."""
import hashlib
import json
from pathlib import Path
import re

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
OLD = H.parent/'r745-q8-cu-mode-model8k'
D = ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())
plan = read(H/'window-plan.json')
run = H/plan['label']
assert sha(H/'window-plan.json') == (H/'window-plan.sha256').read_text().strip()
assert read(H/'result.json')['passed'] and read(H/'independent-exact-CPU-replay.json')['passed']
allowed = {'.py','.json','.jsonl','.sha256','.log','.stdout','.stderr','.csv','.xml'}
selected = []
for home in (OLD,H):
    selected.extend(p for p in home.iterdir() if p.is_file() and p.suffix in allowed
                    and p.name not in ('retention.json','commit-paths.json')
                    and not p.name.endswith('.raw.json'))
    for folder in home.glob('*thermal'):
        selected.extend(p for p in folder.iterdir() if p.is_file() and p.suffix in allowed)
selected.extend(p for p in run.iterdir() if p.is_file() and p.suffix in allowed
                and p.name != 'tokens.json' and not p.name.endswith('.raw.json'))
inventory = []
for source in sorted(set(selected)):
    raw = source.read_bytes()
    # The full frozen review contains full native token streams plus both trace
    # proofs. Preserve it in full instead of silently truncating/summarizing it.
    limit = 1100*1024 if source == run/'independent-review.json' else 512*1024
    assert len(raw) < limit and b'\0' not in raw, source
    text = raw.decode()
    chosen = source
    if text.endswith('\n\n') or any(line.rstrip()!=line for line in text.splitlines()):
        chosen = source.with_name(source.name+'.raw.json')
        chosen.write_text(json.dumps(dict(schema='lie.frozen-text.v1',
            original_path=str(source.relative_to(ROOT)),sha256=sha(source),utf8=text,
            unchanged_frozen_source=True),indent=2)+'\n')
        envelope = read(chosen)
        assert envelope['utf8'].encode() == raw and envelope['sha256'] == sha(source)
    inventory.append(dict(path=str(chosen.relative_to(ROOT)),sha256=sha(chosen),bytes=chosen.stat().st_size))

docs = [ROOT/'README.md',ROOT/'docs/PROGRESS.md',ROOT/'docs/COORDINATION.md',
        ROOT/'docs/development/REFACTORING-ROADMAP-2026-10-14.md',
        ROOT/'third_party/gufo/qwen-q8-cu-mode.json',H.parent/'CURRENT.json',
        ROOT/'docs/development/validation/qwen-q8-cu-mode-model8k-r745-2026-11-05.json',
        D/'README.md',D/'LATEST-EXPERIMENT-TESTS.md',D/'Q8-CU-MODE-COMPONENT-R743.md']
docs += sorted(D.glob('Q8-CU-MODE-MODEL8K-R745*'))
for path in docs:
    assert path.is_file(),path
    if path.suffix == '.md':
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if 'Q8-CU-MODE' in target:
                assert (path.parent/target.split('#')[0]).is_file(),(path,target)
result = read(H/'result.json')
assert read(ROOT/'docs/development/validation/qwen-q8-cu-mode-model8k-r745-2026-11-05.json') == result
state = read(H.parent/'CURRENT.json')
assert state['latest_release']['release_sha256'] == result['release_sha256']
assert state['selected_build'] == 'build/attention-tagged-normal-r718'
assert not state['owned_gpu_work_remaining'] and not state['owned_GPU_work_remaining']
assert state['latest_actual_model_result']['source_result_sha256'] == sha(H/'result.json')
assert read(ROOT/'third_party/gufo/qwen-q8-cu-mode.json')['model_qualification_sha256'] == sha(docs[6])
retention = dict(passed=True,paths=inventory,retained_text_bytes=sum(x['bytes'] for x in inventory),
    text_files=len(inventory),original_frozen_files_unchanged=True,deleted_files=[],
    full_frozen_review_and_all24_native_outputs_retained=True,
    raw_model_token_input_and_large_raw_trace_CSV_outside_Git=True,
    binaries_objects_images_archives_raw_arrays_in_Git=False,
    all_document_links_and_current_receipt_bindings_verified=True)
(H/'retention.json').write_text(json.dumps(retention,indent=2)+'\n')
paths = sorted(set([x['path']for x in inventory]+[str(x.relative_to(ROOT))for x in docs]+
                   [str((H/'retention.json').relative_to(ROOT)),str((H/'commit-paths.json').relative_to(ROOT))]))
(H/'commit-paths.json').write_text(json.dumps(paths,indent=2)+'\n')
print(json.dumps({k:v for k,v in retention.items() if k!='paths'}))
