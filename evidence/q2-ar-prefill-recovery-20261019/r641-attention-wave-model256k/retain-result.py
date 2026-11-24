# SPDX-License-Identifier: MIT
"""Stage exact compact textual evidence; keep full raw payloads in the archive."""
import base64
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


assert read(H / 'publication-check.json')['passed']
archive = read(H / 'large-raw-evidence.json')
assert sha(R / archive['path']) == archive['sha256']
kept = []
omitted = []
skip = {'retained-text-inventory.json', 'stage-result-paths.json', 'retention-final-check.json'}
suffixes = {'.json', '.py', '.log', '.xml', '.sha256', '.txt', '.jsonl', '.csv', '.stderr'}
for path in sorted(H.rglob('*')):
    if not path.is_file() or path.is_symlink() or path.name in skip:
        continue
    if '__pycache__' in path.parts or any(part.startswith(('retention-', 'result-retention-', 'result-verification-')) for part in path.relative_to(H).parts[:-1]):
        continue
    if path.suffix not in suffixes:
        continue
    if path.name.endswith('_kernel_trace.csv') or path.stat().st_size > 524288:
        omitted.append(dict(path=str(path.relative_to(R)), bytes=path.stat().st_size,
                            reason='Exact raw trace/large metadata remain in the verified archive and extracted evidence'))
        continue
    raw = path.read_bytes()
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        continue
    target = path
    if (b'\r' in raw or text.endswith('\n\n') or
            any(line.rstrip(' \t') != line for line in text.splitlines())):
        target = path.with_name(path.name + '.raw.json')
        if target.exists():
            prior = read(target)
            encoded = next((prior[key] for key in ('base64', 'data', 'bytes')
                            if isinstance(prior.get(key), str)), None)
            assert encoded is not None and base64.b64decode(encoded) == raw, target
        else:
            target.write_text(json.dumps(dict(schema='lie.exact-text-wrapper.v1',
                                              path=str(path.relative_to(R)),
                                              sha256=hashlib.sha256(raw).hexdigest(),
                                              bytes=len(raw), base64=base64.b64encode(raw).decode()),
                                         indent=2) + '\n')
    kept.append(dict(path=str(target.relative_to(R)), original=str(path.relative_to(R)),
                     sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), wrapped=target != path))
for entry in kept:
    path = R / entry['path']
    if entry['wrapped']:
        wrapper = read(path)
        encoded = next(wrapper[key] for key in ('base64', 'data', 'bytes')
                       if isinstance(wrapper.get(key), str))
        raw = base64.b64decode(encoded)
    else:
        raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry['sha256'] and len(raw) == entry['bytes']
inventory = H / 'retained-text-inventory.json'
inventory.write_text(json.dumps(dict(passed=True, GPU_used=False,
                                     exact_text_files=kept, omitted_from_Git=omitted,
                                     raw_archive=archive, raw_bytes_unchanged=True,
                                     existing_wrappers_not_rewritten=True, binary_in_Git=False),
                                indent=2) + '\n')
paths = sorted({entry['path'] for entry in kept} | {str(inventory.relative_to(R))})
(H / 'stage-result-paths.json').write_text(json.dumps(paths, indent=2) + '\n')
subprocess.run(['git', 'add', '-f', '--', *paths], cwd=R, check=True)
print(json.dumps(dict(passed=True, retained_paths=len(paths), raw_records=len(kept),
                      omitted_large_or_trace_files=len(omitted), archive_in_Git=False)))
