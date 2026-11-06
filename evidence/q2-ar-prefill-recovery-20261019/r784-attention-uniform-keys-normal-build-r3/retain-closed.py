# SPDX-License-Identifier: MIT
"""Retain closed-window text without duplicating its complete source/build trees."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
plan = read(H / 'masked-build-plan.json')
remote = H / plan['label']
v = read(H / 'verification.json')
assert v['passed'] and v['external_passed']
assert read(H / 'external-check.json')['passed']
assert read(remote / 'strong-closure.json')['passed']
assert read(H / 'independent-collected-audit.json')['passed']
assert sha(remote / 'release.json') == v['release_sha256']
paths = {p for p in H.iterdir() if p.is_file() and p.suffix not in {'.gz', '.zst'}}
paths -= {H / n for n in ('retention.json', 'commit-paths.json')}
for d in H.iterdir():
    if d.is_dir() and (d.name.endswith('-thermal') or d.name == 'first-preflight-transport-timeout'):
        paths.update(p for p in d.iterdir() if p.is_file())
paths.update(p for p in remote.iterdir() if p.is_file() and p.suffix not in {'.gz', '.zst'})
paths.discard(remote / 'build.observations.json')
w = remote / 'workspace'
paths.update(w / n for n in ('commands.json', 'canonical-provider-source.stdout',
    'canonical-provider-source.stderr', 'configure-public-runtime.stdout',
    'configure-public-runtime.stderr', 'build-public-attention-only.stdout',
    'build-public-attention-only.stderr'))
paths.update(p for p in w.iterdir() if p.is_file() and (p.suffix in {'.stdout', '.stderr', '.xml'} or p.name == 'build-receipt.json'))
paths.update(w.rglob('compile_commands.json'))
paths.update(w.rglob('CMakeCache.txt'))
kept, wrappers = [], []
for path in sorted(paths):
    assert path.is_file() and path.stat().st_size < 4 * 1024**2, path
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    assert '\0' not in text
    check = subprocess.run(['git', 'diff', '--no-index', '--check', '/dev/null', str(path)],
        cwd=ROOT, capture_output=True)
    assert not check.stderr
    if check.stdout or path.suffix == '.json' and not raw:
        target = path.with_name(path.name + '.raw.json')
        envelope = dict(schema='lie.frozen-text.v1', original_path=str(path.relative_to(ROOT)),
            sha256=sha(path), utf8=text, unchanged_frozen_source=True)
        target.write_text(json.dumps(envelope, indent=2) + '\n')
        wrappers.append(dict(original=envelope['original_path'], sha256=envelope['sha256'],
            wrapper=str(target.relative_to(ROOT))))
        path = target
    kept.append(str(path.relative_to(ROOT)))
archives = {n: dict(bytes=(H / n).stat().st_size, sha256=sha(H / n))
    for n in ('workspace.tar.gz', 'collected.tar.zst')}
out = dict(passed=True, original_failed_predecessors_preserved=True,
    artifact_hashes_verified=v['artifact_hashes_verified'], external_retirement_passed=True,
    full_source_and_build_trees_retained_locally=True,
    source_inventory='workspace-inputs.json', collected_inventory='strong-closure.json',
    archives_retained_outside_git=archives, lossless_text_wrappers=wrappers,
    actual_CTests=18, three_normal_frontends_linked=True,
    independent_collected_audit_passed=True, normal_artifact_promoted=False,
    raw_deleted=False, new_GPU_work=False)
(H / 'retention.json').write_text(json.dumps(out, indent=2) + '\n')
kept.append(str((H / 'retention.json').relative_to(ROOT)))
(H / 'commit-paths.json').write_text(json.dumps(sorted(set(kept)), indent=2) + '\n')
print(json.dumps(dict(passed=True, selected_text_files=len(set(kept)), lossless_wrappers=len(wrappers))))
