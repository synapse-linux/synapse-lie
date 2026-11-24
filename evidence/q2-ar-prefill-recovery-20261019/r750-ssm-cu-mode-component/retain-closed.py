# SPDX-License-Identifier: MIT
"""Retain closed experiment text and exact hashes, excluding raw binary payloads."""
import hashlib
import json
from pathlib import Path
import re

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert read(H / 'result.json')['passed']
assert read(H / 'publication-thermal/result.json')['exit_code'] == 0
homes = [E / 'r748-ssm-cu-mode-build', E / 'r749-ssm-cu-mode-build-r2', H]
paths = set()
for home in homes:
    paths.update(p for p in home.iterdir() if p.is_file() and p.suffix in {
        '.py', '.json', '.jsonl', '.sha256', '.log', '.stderr'})
    for directory in home.iterdir():
        if not directory.is_dir() or directory.name == 'package-inputs':
            continue
        if directory.name.endswith('thermal'):
            paths.update(p for p in directory.iterdir() if p.is_file()
                and p.suffix in {'.json', '.log', '.jsonl'})
        if not directory.name.startswith('lie-'):
            continue
        paths.update(p for p in directory.iterdir() if p.is_file() and p.suffix in {
            '.json', '.jsonl', '.py', '.log', '.stderr'})
        numerical = directory / 'numerical'
        if numerical.is_dir():
            paths.update(p for p in numerical.iterdir() if p.is_file() and p.suffix in {
                '.json', '.jsonl', '.log'})
        workspace = directory / 'workspace'
        if workspace.is_dir():
            paths.update(p for p in workspace.iterdir() if p.is_file() and p.suffix in {
                '.py', '.json', '.stdout', '.stderr', '.xml'})
            paths.update(p for p in workspace.rglob('compile_commands.json'))
        for name in ('workspace/numerical-images', 'independent-numerical-images'):
            target = directory / name
            if target.is_dir():
                paths.update(p for p in target.iterdir() if p.is_file() and p.suffix in {'.txt', '.json'})
ignored = {'closed-retention.json', 'closed-commit-paths.json', 'retention-final-check.json'}
inventory = {}
for path in sorted(paths):
    if path.name in ignored or path.name.endswith('.raw.json') or path.is_symlink():
        continue
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    retained = path
    envelope = bool(re.search(r'[ \t]+$', text, re.M)) or text.endswith('\n\n')
    if envelope:
        retained = path.with_name(path.name + '.raw.json')
        retained.write_text(json.dumps(dict(schema='lie.frozen-text.v1',
            original_path=str(path.relative_to(R)), sha256=sha(path), utf8=text,
            unchanged_frozen_source=True), ensure_ascii=True, indent=2) + '\n')
    inventory[str(path.relative_to(R))] = dict(bytes=len(raw), sha256=sha(path),
        retained_path=str(retained.relative_to(R)), retained_sha256=sha(retained),
        exact_text_envelope=envelope)
assert inventory
manifest = dict(passed=True, original_frozen_inputs_unchanged=True,
    text_files=len(inventory), bytes=sum(row['bytes'] for row in inventory.values()),
    raw_binary_payloads_in_git=False, raw_arrays_retained_remote=True,
    raw_arrays_sha256=read(H / 'corrected-saved-CPU-replay.json')['artifact_hashes_verified']['numerical/arrays.bin.gz'],
    inventory=inventory)
(H / 'closed-retention.json').write_text(json.dumps(manifest, indent=2) + '\n')
commit_paths = sorted({row['retained_path'] for row in inventory.values()} | {
    str((H / 'closed-retention.json').relative_to(R)),
    str((H / 'closed-commit-paths.json').relative_to(R))})
(H / 'closed-commit-paths.json').write_text(json.dumps(commit_paths, indent=2) + '\n')
for name, row in inventory.items():
    assert sha(R / name) == row['sha256']
    assert sha(R / row['retained_path']) == row['retained_sha256']
    if row['exact_text_envelope']:
        envelope = read(R / row['retained_path'])
        assert hashlib.sha256(envelope['utf8'].encode()).hexdigest() == row['sha256']
print(json.dumps(dict(passed=True, text_files=len(inventory), retained_bytes=manifest['bytes'],
    raw_binary_payloads_in_git=False)))
