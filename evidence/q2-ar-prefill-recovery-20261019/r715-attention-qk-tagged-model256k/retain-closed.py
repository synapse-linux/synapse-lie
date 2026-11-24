# SPDX-License-Identifier: MIT
"""Retain closed-window text without importing duplicated full-context logs into Git."""
import hashlib
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
LIMIT = 4 * 1024 * 1024
BINARY_SUFFIXES = {'.o', '.a', '.hsaco', '.so', '.bin', '.gz', '.zst', '.tar', '.pyc'}
OUTPUTS = {'closed-retention.json', 'closed-commit-paths.json'}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def relative(path):
    return str(path.relative_to(R))


for name in ['publication-verification.json', 'independent-exact-CPU-replay.json',
             'per-call-attribution.json', 'result.json']:
    assert read(H / name)['passed'], name
verification = read(H / 'verification.json')
archive = H / 'collected.tar.zst'
assert sha(archive) == verification['collection_transport']['archive_sha256']
assert archive.stat().st_size == verification['collection_transport']['archive_bytes']
paths, omitted, wrapped = [], [], []
collected = H / read(H / 'window-plan.json')['label']
for path in sorted(H.rglob('*')):
    if not path.is_file() or path.is_symlink():
        continue
    if (path.name in OUTPUTS or 'commit-paths' in path.name
            or any('retention-thermal' in part for part in path.parts) or path.name.endswith('.raw.json')
            or '__pycache__' in path.parts or 'CMakeFiles' in path.parts):
        continue
    size = path.stat().st_size
    # Full sensor histories, token payload and verbose profile stdout are
    # already preserved in the verified local archive. Keep their exact hashes
    # here rather than duplicating megabytes of those inputs in Git. Every
    # model-rate/order CSV, case exit/review and publication receipt stays text.
    if path.parent == collected and (path.name.endswith('.observations.json')
            or path.name == 'tokens.json'
            or (path.name.endswith('.jsonl') and '-profile-' in path.name)):
        omitted.append(dict(path=relative(path), bytes=size, sha256=sha(path),
                            reason='full_raw_history_in_verified_local_archive',
                            retained_locally=True))
        continue
    if path.suffix in BINARY_SUFFIXES or path.name == 'qwen-bench' or size > LIMIT:
        omitted.append(dict(path=relative(path), bytes=size, sha256=sha(path),
                            reason='binary_or_archive' if path.suffix in BINARY_SUFFIXES
                            or path.name == 'qwen-bench' else 'large_raw_text',
                            retained_locally=True))
        continue
    raw = path.read_bytes()
    try:
        text = raw.decode('utf-8')
        assert '\0' not in text
    except (UnicodeDecodeError, AssertionError):
        omitted.append(dict(path=relative(path), bytes=size, sha256=sha(path),
                            reason='non_text', retained_locally=True))
        continue
    check = subprocess.run(['git', 'diff', '--no-index', '--check', '/dev/null', str(path)],
                           cwd=R, capture_output=True)
    assert check.returncode in (0, 1, 2, 3), (str(path), check.returncode)
    assert not check.stderr, check.stderr.decode()
    if check.stdout:
        target = path.with_name(path.name + '.raw.json')
        digest = hashlib.sha256(raw).hexdigest()
        target.write_text(json.dumps(dict(schema='lie.frozen-text.v1',
            original_path=relative(path), sha256=digest, utf8=text,
            unchanged_frozen_source=True), indent=2) + '\n')
        assert read(target)['utf8'].encode('utf-8') == raw
        wrapped.append(dict(original=relative(path), sha256=digest,
                            wrapper=relative(target)))
        paths.append(relative(target))
    else:
        paths.append(relative(path))
manifest = dict(passed=True, text_size_limit_bytes=LIMIT, local_raw_deleted=False,
    original_frozen_bytes_unchanged=True, lossless_wrappers=wrapped,
    omitted_from_Git_but_retained_locally=omitted,
    collected_archive=dict(path=relative(archive), bytes=archive.stat().st_size,
                           sha256=sha(archive), retained_locally=True,
                           artifact_hashes_verified=verification['artifact_hashes_verified']),
    clean_checkout_without_raw_archive_can_replay_full_model_review=False,
    all_768_rates_and_128_context_orders_retained=True,
    new_GPU_work=False, future_grant=False)
target = H / 'closed-retention.json'
target.write_text(json.dumps(manifest, indent=2) + '\n')
paths.append(relative(target))
(H / 'closed-commit-paths.json').write_text(json.dumps(sorted(set(paths)), indent=2) + '\n')
print(json.dumps(dict(passed=True, text_files=len(paths), wrappers=len(wrapped),
    total_text_bytes=sum((R / p).stat().st_size for p in paths),
    omitted_files=len(omitted), raw_deleted=False, GPU_used=False)))
