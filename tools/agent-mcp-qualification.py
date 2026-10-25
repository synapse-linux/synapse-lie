# SPDX-License-Identifier: MIT
"""Verify isolated existing SDK payload roots; download only reference archives."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.parse
import urllib.request
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cached-root', action='append', default=[], metavar='NAME=PATH', required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
pins = json.loads((Path(__file__).resolve().parents[1]/'tests/agent/mcp_upstream_pins.json').read_text())
roots = {}
for value in args.cached_root:
    name, separator, directory = value.partition('=')
    assert separator and name not in roots, 'Use one NAME=PATH per pinned distribution'
    roots[name] = Path(directory)
assert set(roots) == {pin['name'] for pin in pins['distributions']}, 'Provide every pinned distribution root'
records = []
for pin in pins['distributions']:
    root = roots[pin['name']]
    assert root.is_absolute() and root.is_dir() and not root.is_symlink(), str(root)
    url = urllib.parse.urlsplit(pin['url'])
    assert url.scheme == 'https' and url.hostname == 'files.pythonhosted.org' and not url.username
    with urllib.request.urlopen(pin['url'], timeout=30) as response:
        raw = response.read(8388609)
    assert len(raw) <= 8388608 and hashlib.sha256(raw).hexdigest() == pin['wheel_sha256']
    files = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for item in archive.infolist():
            if item.is_dir() or item.filename.endswith('.dist-info/RECORD'):
                continue
            relative = Path(item.filename)
            assert not relative.is_absolute() and '..' not in relative.parts
            path = root/relative
            expected = archive.read(item)
            assert path.is_file() and not path.is_symlink() and path.read_bytes() == expected, str(path)
            files[item.filename] = hashlib.sha256(expected).hexdigest()
    matrix = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    assert hashlib.sha256(matrix).hexdigest() == pin['payload_manifest_sha256']
    extras = [str(path.relative_to(root)) for path in root.rglob('*') if path.is_file() and
              str(path.relative_to(root)) not in files and '__pycache__' not in path.parts and
              '.dist-info/' not in str(path.relative_to(root))]
    assert not extras, extras
    records.append({'name': pin['name'], 'version': pin['version'], 'root': str(root), 'url': pin['url'],
                    'wheel_sha256': pin['wheel_sha256'], 'files': files, 'installed': False, 'existing_cache_only': True})
    print(pin['name'], pin['version'], len(files), 'official payload verified')
manifest = {'schema': 1, 'scope': 'Read-only existing cache qualification; no dependency installation',
            'cache_mutated': False, 'system_mutated': False, 'records': records}
args.output.parent.mkdir(parents=True, exist_ok=True)
temporary = args.output.with_name(args.output.name+'.tmp')
temporary.write_text(json.dumps(manifest, indent=2)+'\n')
temporary.replace(args.output)
print('Manifest:', args.output)
