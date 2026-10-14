#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Import the complete independently pinned engine, preserving recipe patch order."""
from pathlib import Path
import hashlib
import io
import json
import subprocess
import tarfile

root = Path(__file__).resolve().parent.parent
upstream = root / '.deps/tensorfold-v0.3.6.3'
recipe = root / '.deps/tensorfold-recipe-c506d4c'
pin = '191188075bca56a7c71074a79375eb4c1cb22e1c'
recipe_pin = 'c506d4c1498a32be7f8f9bd5555a2105caea9c10'
out = root / 'third_party/tensorfold-path'
if out.exists():
    raise SystemExit('Import destination already exists; preserve the existing source')
archive = subprocess.check_output(['git', '-C', str(upstream), 'archive', pin, 'src', 'LICENSE', 'pyproject.toml'])
out.mkdir()
base = {}
with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
    for member in tar:
        name = Path(member.name)
        if name.is_absolute() or '..' in name.parts or not (member.isfile() or member.isdir()):
            raise RuntimeError('Unsupported pinned source archive entry')
        target = out / name
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            data = tar.extractfile(member).read()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            base[member.name] = hashlib.sha256(data).hexdigest()
patches = []
names = subprocess.check_output(['git', '-C', str(recipe), 'ls-tree', '-r', '--name-only', recipe_pin, 'patches']).decode().splitlines()
for name in sorted(n for n in names if n.split('/')[-1][:4] in [f'{i:04}' for i in range(1, 9)]):
    data = subprocess.check_output(['git', '-C', str(recipe), 'show', recipe_pin + ':' + name])
    patch = out / name
    patch.parent.mkdir(parents=True, exist_ok=True)
    patch.write_bytes(data)
    result = subprocess.run(['patch', '--batch', '--forward', '-p0', '-d', str(out / 'src')], input=data, capture_output=True)
    patches.append({'path': name, 'sha256': hashlib.sha256(data).hexdigest(),
                    'exit_code': result.returncode, 'stdout': result.stdout.decode(), 'stderr': result.stderr.decode()})
    if result.returncode:
        (out / 'import-failure.json').write_text(json.dumps(patches, indent=2) + '\n')
        raise SystemExit(result.returncode)
assert len(patches) == 8
files = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(out.rglob('*')) if p.is_file()}
manifest = {'source_pin': pin, 'recipe_pin': recipe_pin,
            'scope': 'Complete upstream src tree plus the existing recipe patches 0001..0008; no selected-kernel rewrite',
            'upstream_files': base, 'patches': patches, 'files': files}
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps({'source_pin': pin, 'source_files': len(base), 'final_files': len(files), 'patches': len(patches)}))
