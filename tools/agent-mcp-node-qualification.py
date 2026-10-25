# SPDX-License-Identifier: MIT
"""Compare already present MCP qualification packages with pinned npm archives.

This reads existing packages and reference archives. It never extracts an
archive, installs a dependency, runs a package script or writes to the cache.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import urllib.parse
import urllib.request


def qualify(base):
    pins = json.loads((Path(__file__).resolve().parents[1]/'tests/agent/mcp_node_pins.json').read_text())
    assert base.is_absolute() and base.resolve() == base and base.is_dir()
    records = []
    for pin in pins['packages']:
        root = base/pin['name']
        assert root.is_dir() and root.resolve() == root
        address = urllib.parse.urlsplit(pin['url'])
        assert address.scheme == 'https' and address.hostname == 'registry.npmjs.org' and not address.username
        with urllib.request.urlopen(pin['url'], timeout=30) as response:
            raw = response.read(16777217)
        assert len(raw) <= 16777216 and hashlib.sha256(raw).hexdigest() == pin['archive_sha256']
        assert 'sha512-'+base64.b64encode(hashlib.sha512(raw).digest()).decode() == pin['integrity']
        files, size = {}, 0
        with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
            for item in archive:
                if item.isdir():
                    continue
                assert item.isfile() and item.name.startswith('package/') and 0 <= item.size <= 16777216
                relative = PurePosixPath(item.name).relative_to('package')
                assert relative.parts and '..' not in relative.parts and not relative.is_absolute()
                name = str(relative)
                assert name not in files and len(files) < 4096
                expected = archive.extractfile(item).read()
                size += len(expected)
                assert size <= 67108864
                path = root/name
                assert path.resolve() == path and path.is_file() and path.read_bytes() == expected, str(path)
                files[name] = hashlib.sha256(expected).hexdigest()
        actual = set()
        for path in root.rglob('*'):
            assert not path.is_symlink() and (path.is_file() or path.is_dir()), str(path)
            if path.is_file():
                actual.add(str(path.relative_to(root)))
        assert actual == set(files), (pin['name'], actual-set(files), set(files)-actual)
        matrix = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
        assert hashlib.sha256(matrix).hexdigest() == pin['payload_manifest_sha256']
        metadata = json.loads((root/'package.json').read_text())
        assert metadata['name'] == pin['name'] and metadata['version'] == pin['version']
        records.append(dict(pin, root=str(root), files=files, size_bytes=size))
        print(pin['name'], pin['version'], len(files), 'official files verified', flush=True)
    return {'schema': 1, 'implementation': pins['implementation'], 'sdk': pins['sdk'], 'protocol': pins['protocol'],
            'scope': 'Read-only existing cache qualification; reference downloads only; no dependency installation',
            'installed': False, 'cache_modified': False, 'records': records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cached-node-modules', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = qualify(args.cached_node_modules)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name+'.tmp')
    temporary.write_text(json.dumps(manifest, indent=2)+'\n')
    temporary.replace(args.output)
    print('Manifest:', args.output)
