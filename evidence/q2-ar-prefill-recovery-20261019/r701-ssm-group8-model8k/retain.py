# SPDX-License-Identifier: MIT
"""Preserve original text bytes, hashes and failures; exclude GPU/build binaries."""
import hashlib
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
assert json.loads((H / 'publication-verification.json').read_bytes())['passed']
paths = []
wrapped = []
excluded = []
suffixes = {'.o', '.a', '.hsaco', '.so', '.bin', '.gz', '.zst', '.tar', '.pyc'}
for sub in ['r698-ssm-group8-model-preparation', 'r699-ssm-group8-model8k', 'r700-ssm-group8-residency-fix', 'r701-ssm-group8-model8k']:
    for p in sorted((E / sub).rglob('*')):
        if not p.is_file():
            continue
        if (p.is_symlink() or p.suffix in suffixes
                or p.name in {'qwen-bench', 'CMakeCache.txt', 'cmake.check_cache', 'commit-paths.json'}
                or any(part in {'CMakeFiles', '__pycache__'} for part in p.parts)
                or any(part.startswith('refused-target-') for part in p.parent.parts)):
            excluded.append(str(p.relative_to(R)))
            continue
        if p.name.endswith('.raw.json'):
            continue
        raw = p.read_bytes()
        if b'\0' in raw:
            excluded.append(str(p.relative_to(R)))
            continue
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            excluded.append(str(p.relative_to(R)))
            continue
        check = subprocess.run(['git', 'diff', '--no-index', '--check', '/dev/null', str(p)], cwd=R, capture_output=True)
        # --no-index reports differences (bit1) and whitespace (bit2) together.
        assert check.returncode in [0, 1, 2, 3], (str(p), check.returncode)
        if check.stderr:
            raise RuntimeError(check.stderr.decode())
        if check.stdout:
            target = p.with_name(p.name + '.raw.json')
            digest = hashlib.sha256(raw).hexdigest()
            target.write_text(json.dumps(dict(schema='lie.frozen-text.v1', original_path=str(p.relative_to(R)),
                sha256=digest, utf8=text, unchanged_frozen_source=True), indent=2) + '\n')
            restored = json.loads(target.read_text())['utf8'].encode('utf-8')
            assert restored == raw
            assert hashlib.sha256(restored).hexdigest() == digest
            paths.append(str(target.relative_to(R)))
            wrapped.append(dict(original=str(p.relative_to(R)), sha256=digest, wrapper=str(target.relative_to(R))))
        else:
            paths.append(str(p.relative_to(R)))
manifest = dict(passed=True, lossless_wrappers=wrapped, excluded_build_and_binary_paths=excluded,
    original_frozen_bytes_unchanged=True, raw_arrays_and_GPU_objects_not_staged=True,
    files=len(paths), new_GPU_work=False)
f = H / 'retention-check.json'
f.write_text(json.dumps(manifest, indent=2) + '\n')
paths.append(str(f.relative_to(R)))
(H / 'commit-paths.json').write_text(json.dumps(sorted(set(paths)), indent=2) + '\n')
print(json.dumps(dict(passed=True, text_files=len(paths), lossless_wrappers=len(wrapped),
    total_text_bytes=sum((R / path).stat().st_size for path in paths), excluded_files=len(excluded))))
