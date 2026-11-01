# SPDX-License-Identifier: MIT
"""Retain exact small preparation text; keep binaries outside Git."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda path: json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

prepared = read(H / 'preparation.json')
assert prepared['passed'] and not prepared['GPU_used']
assert read(H / 'binary-audit.json')['original_selected_native_object']
for name, digest in prepared['source_sha256'].items():
    assert sha(R / name) == digest, name
paths, excluded, wrappers = [], [], []
for path in sorted(H.rglob('*')):
    if not path.is_file() or path.is_symlink():
        continue
    if path.name in ('retention.json', 'commit-paths.json') or path.name.endswith('.raw.json'):
        continue
    if '__pycache__' in path.parts or any('retention-thermal' in part for part in path.parts):
        continue
    if path.suffix in ('.o', '.a', '.hsaco', '.bin', '.so', '.pyc', '.gz', '.zst', '.tar') or path.stat().st_size > 4 * 1024 * 1024:
        excluded.append(dict(path=str(path.relative_to(R)), sha256=sha(path), deleted=False))
        continue
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    assert '\0' not in text
    check = subprocess.run(['git', 'diff', '--no-index', '--check', '/dev/null', str(path)], cwd=R, capture_output=True)
    assert check.returncode in (0, 1, 2, 3) and not check.stderr
    if check.stdout:
        target = path.with_name(path.name + '.raw.json')
        target.write_text(json.dumps(dict(schema='lie.frozen-text.v1', original_path=str(path.relative_to(R)),
            sha256=sha(path), utf8=text, unchanged_frozen_source=True), indent=2) + '\n')
        assert read(target)['utf8'].encode() == raw
        wrappers.append(dict(path=str(path.relative_to(R)), wrapper=str(target.relative_to(R)), sha256=sha(path)))
        paths.append(str(target.relative_to(R)))
    else:
        paths.append(str(path.relative_to(R)))
(H / 'retention.json').write_text(json.dumps(dict(passed=True, source_bytes_unchanged=True,
    GPU_used=False, binaries_not_staged=True, excluded=excluded, wrappers=wrappers, deleted=False), indent=2) + '\n')
paths += [str((H / 'retention.json').relative_to(R)), str((H / 'commit-paths.json').relative_to(R))]
(H / 'commit-paths.json').write_text(json.dumps(sorted(set(paths)), indent=2) + '\n')
print(json.dumps(dict(passed=True, retained_text_paths=len(paths), excluded_binary_paths=len(excluded),
    bytes=sum((R / name).stat().st_size for name in paths), GPU_used=False)))
