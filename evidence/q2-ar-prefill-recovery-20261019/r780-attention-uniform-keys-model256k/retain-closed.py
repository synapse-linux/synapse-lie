# SPDX-License-Identifier: MIT
"""Retain bounded closed-scope metadata; keep raw arrays/images/archive outside Git."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert read(H / 'finish-closed-result.json')['passed']
assert read(H / 'publication-verification.json')['passed']
plan = read(H / 'window-plan.json')
remote = H / plan['label']
strong = read(remote / 'strong-closure.json')
assert strong['passed'] and read(remote / 'release.json')['passed']
paths, omitted, wrapped = [], [], []
ignore = {'retention.json', 'commit-paths.json', 'selected-commit-paths.json',
          'closed-retention.json', 'closed-commit-paths.json'}
binary_suffixes = {'.o', '.a', '.so', '.hsaco', '.bin', '.gz', '.zst', '.tar', '.pyc'}
for path in sorted(H.rglob('*')):
    if not path.is_file() or path.is_symlink():
        continue
    rel = path.relative_to(H)
    if '__pycache__' in rel.parts or path.name in ignore:
        continue
    if any(part.startswith('closed-retention-thermal') for part in rel.parts):
        continue
    raw_sample = path.name in {'tokens.json', 'reference-frontiers.json', 'independent-review.json'}
    raw_sample |= path.name.endswith('-case-review.json')
    raw_sample |= path.name.endswith('.observations.json')
    raw_sample |= path.suffix == '.jsonl' and path.name != 'keeper-progress.jsonl' and 'temperatures' not in path.name
    raw_sample |= any(part.endswith('-profile') for part in rel.parts)
    if raw_sample or path.suffix in binary_suffixes or path.stat().st_size > 4 * 1024**2:
        omitted.append(dict(path=str(path.relative_to(R)), bytes=path.stat().st_size,
            sha256=sha(path), retained_locally=True, raw_sample_or_profiler_data=raw_sample))
        continue
    raw = path.read_bytes()
    try:
        text = raw.decode('utf-8')
        assert '\0' not in text
    except (UnicodeError, AssertionError):
        continue
    check = subprocess.run(['git', 'diff', '--no-index', '--check', '/dev/null', str(path)],
        cwd=R, capture_output=True)
    assert not check.stderr
    if check.stdout or (path.suffix == '.json' and not raw):
        target = path.with_name(path.name + '.raw.json')
        envelope = dict(schema='lie.frozen-text.v1', original_path=str(path.relative_to(R)),
            sha256=sha(path), utf8=text, unchanged_frozen_source=True)
        if target.exists():
            saved = read(target)
            assert saved['sha256'] == envelope['sha256'] and saved['utf8'].encode() == raw
        else:
            target.write_text(json.dumps(envelope, indent=2) + '\n')
        paths.append(str(target.relative_to(R)))
        wrapped.append(dict(original=str(path.relative_to(R)), wrapper=str(target.relative_to(R)), sha256=sha(path)))
    else:
        paths.append(str(path.relative_to(R)))
out = dict(passed=True, scope=plan['label'], exact_original_text_preserved=True,
    archive_sha256=read(H / 'verification.json')['collection_transport']['archive_sha256'],
    source_artifact_hashes_verified=read(H / 'verification.json')['artifact_hashes_verified'], independent_publication_passed=True,
    raw_samples_images_and_archives_omitted_but_retained=omitted, lossless_text_wrappers=wrapped,
    raw_deleted=False, numerical_or_workload_source_changed=False, new_GPU_work=False)
(H / 'closed-retention.json').write_text(json.dumps(out, indent=2) + '\n')
paths.append(str((H / 'closed-retention.json').relative_to(R)))
(H / 'closed-commit-paths.json').write_text(json.dumps(sorted(set(paths)), indent=2) + '\n')
print(json.dumps(dict(passed=True, retained_text_files=len(set(paths)),
    omitted_local_files=len(omitted), lossless_wrappers=len(wrapped), raw_deleted=False)))
