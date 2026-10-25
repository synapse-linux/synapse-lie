# SPDX-License-Identifier: MIT
"""Verify already available codemode payloads against official npm archives.

No extraction, dependency installation, build scripts or cache writes occur.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

PACKAGES = (('@earendil-works/pi-codemode', '1.4.0', 'codemode_root'),
            ('quickjs-wasi', '3.6.2', 'quickjs_root'))


def fetch(url, limit):
    parsed = urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname != 'registry.npmjs.org' or parsed.username or parsed.fragment:
        raise ValueError('Only official npm registry HTTPS artifacts are accepted')
    with urlopen(Request(url, headers={'User-Agent': 'lie-agent-codemode-qualification/1'}), timeout=30) as response:
        if urlparse(response.url).hostname != 'registry.npmjs.org':
            raise ValueError('Unexpected artifact redirect')
        payload = response.read(limit+1)
    if len(payload) > limit:
        raise ValueError('Qualification payload exceeds its bound')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codemode-root', required=True, type=Path)
    parser.add_argument('--quickjs-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    pins_path = Path(__file__).resolve().parents[1]/'agent-codemode/runtime.json'
    pins = json.loads(pins_path.read_text()) if pins_path.exists() else None
    if args.output.exists():
        raise ValueError('Preserve the previous qualification output; use a new destination')
    records = []
    for name, version, field in PACKAGES:
        root = getattr(args, field).resolve(strict=True)
        metadata_url = 'https://registry.npmjs.org/'+quote(name, safe='')+'/'+version
        metadata = json.loads(fetch(metadata_url, 2*1024*1024))
        if metadata['name'] != name or metadata['version'] != version:
            raise ValueError('Unexpected published package identity')
        dist = metadata['dist']
        archive = fetch(dist['tarball'], 16*1024*1024)
        integrity = 'sha512-'+base64.b64encode(hashlib.sha512(archive).digest()).decode()
        if integrity != dist['integrity']:
            raise ValueError('Official archive integrity mismatch')
        files, total = {}, 0
        with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as package:
            for member in package.getmembers():
                if member.isdir():
                    continue
                if not member.isfile() or not member.name.startswith('package/'):
                    raise ValueError('Unsupported archive member')
                relative = member.name[len('package/'):]
                path = Path(relative)
                if path.is_absolute() or '..' in path.parts or relative in files:
                    raise ValueError('Invalid or duplicate package path')
                total += member.size
                if total > 64*1024*1024:
                    raise ValueError('Expanded payload exceeds its bound')
                payload = package.extractfile(member).read()
                local = root/path
                if local.is_symlink() or local.resolve(strict=True) != local:
                    raise ValueError('Payload must be an ordinary existing file')
                if not local.is_file() or local.read_bytes() != payload:
                    raise ValueError('Installed payload differs from official archive: '+str(local))
                files[relative] = hashlib.sha256(payload).hexdigest()
        actual = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()}
        if actual != set(files):
            raise ValueError('Existing package has unexpected/missing payload files: '+name)
        matrix = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if pins:
            pin = next(item for item in pins['packages'] if item['name'] == name)
            if (pin['version'], pin['integrity'], pin['archive_url'], pin['archive_sha256'], pin['payload_manifest_sha256']) != (
                    version, integrity, dist['tarball'], hashlib.sha256(archive).hexdigest(), matrix):
                raise ValueError('Official payload does not match the recorded runtime pin')
        records.append({'name': name, 'version': version, 'root': str(root), 'metadata_url': metadata_url,
                        'archive_url': dist['tarball'], 'integrity': integrity, 'archive_sha256': hashlib.sha256(archive).hexdigest(),
                        'git_head': metadata.get('gitHead'), 'license': metadata.get('license'),
                        'payload_manifest_sha256': matrix, 'files': files})
        print(f'{name}@{version}: {len(files)} official payload files verified read-only')
    value = {'schema': 1, 'node': '22.23.0', 'installation_performed': False, 'cache_modified': False,
             'scope': 'Existing official runtime payload qualification, not product integration or redistribution license closure',
             'records': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        output.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    main()
