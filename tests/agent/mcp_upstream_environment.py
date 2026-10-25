# SPDX-License-Identifier: MIT
"""Verify existing official dependency payloads before running owned SDK peers."""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys


def load(manifest, root):
    pins = json.loads(Path(__file__).with_name('mcp_upstream_pins.json').read_text())
    local = json.loads(Path(manifest).read_text())
    assert pins['schema'] == local['schema'] == 1
    selected = []
    for pin in pins['distributions']:
        record = next(item for item in local['records'] if item['name'] == pin['name'] and item['version'] == pin['version'])
        assert record['wheel_sha256'] == pin['wheel_sha256'] and record['url'] == pin['url']
        matrix = json.dumps(record['files'], sort_keys=True, separators=(',', ':')).encode()
        assert hashlib.sha256(matrix).hexdigest() == pin['payload_manifest_sha256']
        directory = Path(record['root'])
        assert directory.is_absolute() and directory.is_dir() and not directory.is_symlink()
        for name, digest in record['files'].items():
            relative = Path(name)
            assert not relative.is_absolute() and '..' not in relative.parts
            path = directory/relative
            assert path.is_file() and not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == digest, str(path)
        extras = [str(path.relative_to(directory)) for path in directory.rglob('*') if path.is_file() and
                  str(path.relative_to(directory)) not in record['files'] and '__pycache__' not in path.parts and
                  '.dist-info/' not in str(path.relative_to(directory))]
        assert not extras, extras
        selected.append(directory)
    # Existing bytecode is outside the official wheel payload. Read source and
    # prevent both cache writes and use of bytecode stored beside cached code.
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(Path(root)/'unused-bytecode-cache')
    sys.path[:0] = [str(path) for path in selected]
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    distributions = {canonicalize_name(dist.metadata['Name']): dist for directory in selected
                     for dist in metadata.distributions(path=[str(directory)])}
    pending = [('mcp', set())]
    seen, versions = set(), {}
    while pending:
        name, extras = pending.pop()
        key = canonicalize_name(name)
        marker = (key, tuple(sorted(extras)))
        if marker in seen:
            continue
        seen.add(marker)
        dist = distributions.get(key) or metadata.distribution(name)
        versions[dist.metadata['Name']] = dist.version
        for text in dist.requires or []:
            requirement = Requirement(text)
            if requirement.marker and not any(requirement.marker.evaluate({'extra': extra}) for extra in [*extras, '']):
                continue
            child = distributions.get(canonicalize_name(requirement.name)) or metadata.distribution(requirement.name)
            assert child.version in requirement.specifier, (requirement.name, child.version, str(requirement.specifier))
            pending.append((requirement.name, set(requirement.extras)))
    assert versions['mcp'] == pins['sdk']
    return {'sdk': pins['sdk'], 'protocol': pins['protocol'], 'versions': versions, 'python': sys.version,
            'executable': sys.executable,
            'verified_roots': [str(path) for path in selected], 'installed': False,
            'cache_modified': False, 'source_manifest': str(Path(manifest).resolve())}


if __name__ == '__main__':
    print(json.dumps(load(sys.argv[1], sys.argv[2]), indent=2))
