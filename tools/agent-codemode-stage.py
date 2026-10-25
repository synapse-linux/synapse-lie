# SPDX-License-Identifier: MIT
"""Stage existing pinned codemode payloads and reviewed notices without downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat

SOURCE = Path(__file__).resolve().parents[1]

def regular(path, limit):
    path = Path(path)
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError('Use canonical absolute input paths')
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('Input must be a bounded regular file')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            data = stream.read(limit+1)
        if len(data) > limit or len(data) != info.st_size:
            raise ValueError('Input changed or exceeds its bound')
        return data
    finally:
        os.close(fd)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def relative(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9._/-]+', value):
        raise ValueError('Invalid payload or notice path')
    path = Path(value)
    if path.is_absolute() or any(part in ('', '.', '..') for part in value.split('/')):
        raise ValueError('Invalid payload or notice path')
    return path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--notices', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    pins = json.loads(regular(SOURCE/'agent-codemode/runtime.json', 65536))
    manifest = json.loads(regular(args.manifest, 65536))
    notices = json.loads(regular(args.notices, 262144))
    if (manifest.get('schema') != 1 or manifest.get('node') != pins['node'] or
        not isinstance(manifest.get('records'), list) or len(manifest['records']) != len(pins['packages'])):
        raise ValueError('Runtime qualification does not match pinned packages')
    if (notices.get('schema') != 1 or notices.get('redistribution_notice_coverage_complete') is not True or
        not isinstance(notices.get('license_files'), list) or not 1 <= len(notices['license_files']) <= 128):
        raise ValueError('Codemode redistribution notice inventory is incomplete')
    files, records, total = {}, [], 0
    for pin in pins['packages']:
        matches = [value for value in manifest['records'] if value.get('name') == pin['name']]
        if len(matches) != 1:
            raise ValueError('Missing or duplicate runtime package')
        value = matches[0]
        keys = ('version', 'integrity', 'archive_sha256', 'payload_manifest_sha256')
        if any(value.get(key) != pin[key] for key in keys):
            raise ValueError('Runtime package identity differs from pins')
        if notices.get('payload_pins', {}).get(pin['name']) != pin['archive_sha256']:
            raise ValueError('Notice inventory is not bound to these payloads')
        matrix = value.get('files')
        if not isinstance(matrix, dict) or not 1 <= len(matrix) <= 512:
            raise ValueError('Invalid runtime file inventory')
        canonical = json.dumps(matrix, sort_keys=True, separators=(',', ':')).encode()
        if digest(canonical) != pin['payload_manifest_sha256']:
            raise ValueError('Runtime file inventory differs from pins')
        package_root = Path(value['root'])
        if not package_root.is_absolute() or package_root.resolve(strict=True) != package_root:
            raise ValueError('Runtime package root must be canonical and absolute')
        for name, expected in matrix.items():
            data = regular(package_root/relative(name), 16*1024*1024)
            if digest(data) != expected:
                raise ValueError('Runtime payload bytes differ from pins: '+pin['name']+'/'+name)
            total += len(data)
            if total > 64*1024*1024:
                raise ValueError('Runtime payload exceeds the stage limit')
            files[Path('node_modules')/pin['name']/name] = data
        record = {key: child for key, child in value.items() if key != 'root'}
        record['relative_root'] = 'node_modules/'+pin['name']
        records.append(record)
    for value in notices['license_files']:
        name = relative(value['file'])
        data = regular(args.notices.parent/name, 262144)
        if digest(data) != value['sha256']:
            raise ValueError('Notice text differs from its recorded source')
        files[Path('notices')/name] = data
    files[Path('notices/sources.json')] = regular(args.notices, 262144)
    files[Path('notices/README.md')] = regular(args.notices.parent/'README.md', 65536)
    for name in ['host.mjs', 'configure.mjs', 'runtime.json', 'package.json', 'package-lock.json']:
        files[Path(name)] = regular(SOURCE/'agent-codemode'/name, 1048576)
    files[Path('LICENSE')] = regular(SOURCE/'LICENSE', 65536)
    files[Path('payloads.json')] = (json.dumps({'schema': 1, 'node': pins['node'], 'records': records},
                                            sort_keys=True, separators=(',', ':'))+'\n').encode()
    if (not args.output.is_absolute() or args.output.parent.resolve(strict=True) != args.output.parent or
        args.output.exists() or args.output.is_symlink()):
        raise ValueError('Use a new absolute output directory under a canonical parent')
    args.output.mkdir(mode=0o755)
    for path, data in sorted(files.items()):
        destination = args.output/path
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as output:
            output.write(data)
        destination.chmod(0o644)
    print(json.dumps({'schema': 1, 'files': len(files), 'runtime_bytes': total,
                      'scope': 'Offline copy of pinned payloads; no dependency installation or upstream build'}))

if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise SystemExit('Cannot stage codemode: '+str(error))
