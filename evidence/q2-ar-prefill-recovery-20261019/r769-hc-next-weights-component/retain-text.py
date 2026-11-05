# SPDX-License-Identifier: MIT
"""Retain bounded source/receipts and lossless envelopes, excluding binaries/arrays."""
import hashlib, json
from pathlib import Path

H = Path(__file__).resolve().parent
R, E = H.parents[2], H.parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
allowed = {'.py', '.json', '.sha256', '.stdout', '.stderr', '.log', '.jsonl', '.xml', '.txt'}
files = set()
for name in ('r765-hc-next-weights-preparation', 'r766-hc-next-weights-build',
             'r767-hc-next-weights-qualifier-build', 'r768-hc-next-weights-qualifier-build-r2',
             'r769-hc-next-weights-component'):
    d = E / name
    files.update(p for p in d.iterdir() if p.is_file() and p.suffix in allowed)
    for directory in d.glob('*thermal'):
        if directory.is_dir():
            files.update(p for p in directory.iterdir() if p.is_file() and p.suffix in allowed)
    plan = d / 'masked-build-plan.json'
    if not plan.exists(): plan = d / 'window-plan.json'
    if plan.exists():
        root = d / json.loads(plan.read_text())['label']
        files.update(p for p in root.iterdir() if p.is_file() and p.suffix in allowed)
        if (root / 'workspace').is_dir():
            w = root / 'workspace'
            files.update(p for p in w.iterdir() if p.is_file() and p.suffix in allowed)
            files.update(p for p in w.rglob('audit.json'))
            files.update(p for p in w.rglob('*-ISA.txt'))
            for part in ('independent-numerical-images', 'independent-linked-images'):
                if (root / part).exists():
                    files.update(p for p in (root / part).iterdir() if p.is_file() and p.suffix in allowed)
        if (root / 'loaded-images').exists():
            files.update(p for p in (root / 'loaded-images').iterdir() if p.is_file() and p.suffix in allowed)
files.discard(H / 'retained-text-inventory.json')
rows = []
for p in sorted(files):
    assert p.stat().st_size < 2 * 1024**2, p
    raw = p.read_bytes(); text = raw.decode('utf-8')
    target = p
    bad = any(line.rstrip(' \t') != line for line in text.splitlines()) or text.endswith('\n\n')
    if bad:
        target = H / 'frozen-text' / (str(p.relative_to(E)).replace('/', '__') + '.json')
        target.parent.mkdir(exist_ok=True)
        envelope = dict(schema='lie.frozen-text.v1', original_path=str(p.relative_to(R)),
            sha256=sha(p), utf8=text, unchanged_frozen_source=True)
        target.write_text(json.dumps(envelope, indent=2) + '\n')
        assert json.loads(target.read_text())['utf8'].encode() == raw
    rows.append(dict(original_path=str(p.relative_to(R)), original_sha256=sha(p),
        retained_path=str(target.relative_to(R)), retained_sha256=sha(target), bytes=p.stat().st_size))
out = dict(passed=True, raw_numerical_arrays_or_binaries_included=False, records=rows,
    original_frozen_sources_unchanged=True, total_original_bytes=sum(r['bytes'] for r in rows))
(H / 'retained-text-inventory.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, records=len(rows), bytes=out['total_original_bytes'],
    envelopes=sum(r['retained_path'] != r['original_path'] for r in rows))))
