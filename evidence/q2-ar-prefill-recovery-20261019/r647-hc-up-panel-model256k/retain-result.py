# SPDX-License-Identifier: MIT
"""Retain compact exact evidence; keep large raw payloads outside Git."""
import base64
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert read(H / 'post-exit-result.json')['passed']
    assert read(H / 'publication-verification.json')['passed']
    verification = read(H / 'verification.json')
    assert verification['passed']
    archive = H / 'collected.tar.zst'
    transport = verification['collection_transport']
    assert archive.stat().st_size == transport['archive_bytes']
    assert sha(archive) == transport['archive_sha256']
    plan = read(H / 'window-plan.json')
    strong = read(H / plan['label'] / 'strong-closure.json')
    assert strong['passed']
    wrappers = read(H / 'preparation-retention.json')['lossless_whitespace_wrappers']
    kept = []
    omitted = []
    seen = set()
    skip = {'retained-text-inventory.json', 'stage-result-paths.json', 'retention-check.json'}
    suffixes = {'.json', '.py', '.log', '.xml', '.sha256', '.txt', '.jsonl', '.csv', '.stderr'}
    for path in sorted(H.rglob('*')):
        if not path.is_file() or path.is_symlink() or path.name in skip or '__pycache__' in path.parts:
            continue
        if any(part.startswith(('retention-', 'result-retention-')) for part in path.relative_to(H).parts[:-1]):
            continue
        relative = str(path.relative_to(R))
        if path.suffix not in suffixes or path.name.endswith('_kernel_trace.csv') or path.stat().st_size > 524288:
            digest = sha(path)
            artifact = str(path.relative_to(H / plan['label'])) if path.is_relative_to(H / plan['label']) else None
            if artifact in strong['artifact_hashes']:
                assert strong['artifact_hashes'][artifact] == digest, artifact
            omitted.append(dict(path=relative, sha256=digest, bytes=path.stat().st_size,
                reason='Retained exact on disk; raw GPU payloads and large text are not added to Git',
                bound_in_strong_archive=artifact in strong['artifact_hashes']))
            continue
        raw = path.read_bytes()
        text = raw.decode('utf-8')
        target = path
        if relative in wrappers:
            target = R / wrappers[relative]
            prior = read(target)
            assert prior['utf8'].encode('utf-8') == raw and prior['sha256'] == hashlib.sha256(raw).hexdigest()
        elif b'\r' in raw or text.endswith('\n\n') or any(line.rstrip(' \t') != line for line in text.splitlines()):
            target = path.with_name(path.name + '.raw.json')
            if target.exists():
                prior = read(target)
                assert base64.b64decode(prior['base64'], validate=True) == raw
            else:
                target.write_text(json.dumps(dict(schema='lie.exact-text-wrapper.v1',
                    path=relative, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                    base64=base64.b64encode(raw).decode('ascii')), indent=2) + '\n')
        stored = str(target.relative_to(R))
        if stored in seen:
            continue
        seen.add(stored)
        kept.append(dict(path=stored, original=relative, bytes=len(raw),
            source_sha256=hashlib.sha256(raw).hexdigest(), stored_sha256=sha(target), wrapped=target != path))
    for entry in kept:
        target = R / entry['path']
        assert sha(target) == entry['stored_sha256']
        if entry['wrapped']:
            wrapper = read(target)
            raw = wrapper['utf8'].encode('utf-8') if 'utf8' in wrapper else base64.b64decode(wrapper['base64'], validate=True)
        else:
            raw = target.read_bytes()
        assert len(raw) == entry['bytes'] and hashlib.sha256(raw).hexdigest() == entry['source_sha256']
    inventory = H / 'retained-text-inventory.json'
    inventory.write_text(json.dumps(dict(passed=True, GPU_used=False, exact_text_files=kept,
        omitted_from_Git=omitted, raw_archive=dict(path=str(archive.relative_to(R)),
            bytes=archive.stat().st_size, sha256=transport['archive_sha256']),
        raw_bytes_unchanged=True, existing_wrappers_not_rewritten=True, binary_in_Git=False), indent=2) + '\n')
    d = 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/'
    docs = ['README.md', 'docs/COORDINATION.md', 'docs/PROGRESS.md',
        'docs/development/REFACTORING-ROADMAP-2026-10-14.md',
        'docs/development/validation/qwen-hc-up-panel-model256k-r647-2026-10-31.json',
        d + 'HC-UP-PANEL-MODEL256K-R647.md', d + 'HC-UP-PANEL-MODEL256K-R647-SAMPLES.csv',
        d + 'HC-UP-PANEL-MODEL256K-R647-STAGES.md', d + 'LATEST-EXPERIMENT-TESTS.md',
        'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json']
    paths = sorted({entry['path'] for entry in kept} | {str(inventory.relative_to(R))} | set(docs))
    assert all((R / p).is_file() and not p.endswith(('.o', '.a', '.hsaco', '.zst')) for p in paths)
    (H / 'stage-result-paths.json').write_text(json.dumps(paths, indent=2) + '\n')
    Path('/tmp/lie-r647-result-paths').write_bytes(b''.join(p.encode('utf-8') + b'\0' for p in paths))
    print(json.dumps(dict(passed=True, exact_text_files=len(kept), stage_paths=len(paths),
        omitted_payloads=len(omitted), raw_archive_in_Git=False)))


if __name__ == '__main__':
    main()
