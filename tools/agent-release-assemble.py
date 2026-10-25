# SPDX-License-Identifier: MIT
"""Assemble already qualified component archives; never build, install or publish."""
import argparse
import copy
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile

COMPONENTS = ('base', 'extensions', 'codemode')
BINARY_PATHS = {'bin/lie-agent', 'bin/lie-agent-child'}
RECORD = 'share/lie-agent/qualification.json'
METADATA = 'share/lie-agent/build.json'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def regular(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError('Expected a bounded regular input file')
    value = path.read_bytes()
    if len(value) > limit:
        raise ValueError('Input exceeds its limit')
    return value


def inspect_archive(data):
    files, entries, total = {}, [], 0
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as source:
        for member in source:
            relative = PurePosixPath(member.name)
            if (relative.is_absolute() or '..' in relative.parts or
                not (member.isfile() or member.isdir()) or
                relative.suffix in ('.gguf', '.sqlite', '.db') or
                len(entries) >= 4096 or member.size < 0 or
                member.size > 256*1024*1024 or
                total + member.size > 512*1024*1024):
                raise ValueError('Unsafe or oversized archive member')
            name = str(relative)
            if name in files:
                raise ValueError('Duplicate archive member')
            value = source.extractfile(member).read() if member.isfile() else b''
            total += len(value)
            if total > 512*1024*1024:
                raise ValueError('Archive exceeds its unpacked limit')
            files[name] = value
            entries.append((member, value))
    return files, entries


def assemble(archives, record, output):
    raw = regular(record, 1024*1024)
    qualification = json.loads(raw)
    version = qualification.get('version')
    if (type(qualification.get('schema')) is not int or qualification['schema'] != 1 or
        qualification.get('product') != 'lie-agent' or not isinstance(version, str) or
        not re.fullmatch(r'[0-9]+[.][0-9]+[.][0-9]+(?:-[A-Za-z0-9.]+)?', version) or
        '-dev' in version or qualification.get('publication_authorized') is not False):
        raise ValueError('Invalid release qualification identity')
    gates = qualification.get('gates', {})
    if (set(gates) != {'G'+str(n).zfill(2) for n in range(1, 10)} or
        any(value is not True for value in gates.values()) or
        set(qualification.get('binaries', {})) != BINARY_PATHS or
        not qualification.get('evidence') or not qualification.get('source_digest')):
        raise ValueError('Incomplete release qualification record')
    candidates = qualification.get('candidate_archives', {})
    if not isinstance(candidates, dict) or len(candidates) != len(COMPONENTS):
        raise ValueError('Expected exactly three qualified component archives')
    inputs, seen, owned_files = [], set(), {}
    for name, expected in candidates.items():
        path = Path(name)
        if path.name != name or not name.startswith('lie-agent-'+version+'-'):
            raise ValueError('Candidate archive identity differs from release')
        component = next((c for c in COMPONENTS if name.endswith('-lie-agent-'+c+'.tar.gz')), None)
        if component is None or component in seen:
            raise ValueError('Missing or duplicate release component')
        seen.add(component)
        data = regular(archives/name, 256*1024*1024)
        if len(data) != expected['bytes'] or digest(data) != expected['sha256']:
            raise ValueError('Candidate archive differs from qualification')
        files, entries = inspect_archive(data)
        regular_names = {str(PurePosixPath(m.name)) for m, _ in entries if m.isfile()}
        if any(owned_files[n] != files[n] for n in regular_names & owned_files.keys()):
            raise ValueError('Release components overwrite each other')
        owned_files.update({n: files[n] for n in regular_names})
        if component != 'base' and any(
                not n.startswith(('share/lie-agent/'+component+'/',
                                  'share/doc/lie-agent/', 'share/lie-agent/examples/'))
                for n in regular_names):
            raise ValueError('Optional component writes outside its payload')
        if component == 'base':
            metadata = json.loads(files[METADATA])
            if metadata['version'] != version or metadata['release_qualified'] is not False or RECORD in files:
                raise ValueError('Expected an unpromoted candidate of this version')
            for binary, expected_hash in qualification['binaries'].items():
                if not files[binary].startswith(b'\x7fELF') or digest(files[binary]) != expected_hash:
                    raise ValueError('Qualified executable differs from archive')
        inputs.append((name, component, data, entries))
    # Validate every input before producing a reviewable, exclusive output.
    output.mkdir(mode=0o700)
    result = {'schema': 1, 'product': 'lie-agent', 'version': version,
              'qualification_sha256': digest(raw), 'artifacts': [],
              'binaries': qualification['binaries'], 'binary_bytes_unchanged': True,
              'installed_or_published': False}
    for name, component, data, entries in inputs:
        target = output/name
        if component == 'base':
            with target.open('xb') as file, gzip.GzipFile(filename='', mode='wb', fileobj=file, mtime=0) as compressed, \
                    tarfile.open(fileobj=compressed, mode='w|', format=tarfile.PAX_FORMAT) as archive:
                for member, content in entries:
                    member = copy.copy(member)
                    member.pax_headers = dict(member.pax_headers)
                    if str(PurePosixPath(member.name)) == METADATA:
                        metadata = json.loads(content)
                        metadata.update(release_qualified=True, qualification_record=RECORD)
                        content = (json.dumps(metadata, indent=2)+'\n').encode()
                        member.size = len(content)
                        member.pax_headers.pop('size', None)
                    archive.addfile(member, io.BytesIO(content) if member.isfile() else None)
                member = tarfile.TarInfo(RECORD)
                member.size, member.mode, member.mtime = len(raw), 0o644, 0
                archive.addfile(member, io.BytesIO(raw))
        else:
            with target.open('xb') as file:
                file.write(data)
        value = regular(target, 256*1024*1024)
        (output/(name+'.sha256')).write_text(digest(value)+'  '+name+'\n')
        result['artifacts'].append({'file': name, 'bytes': len(value), 'sha256': digest(value)})
    (output/'qualification.json').write_bytes(raw)
    (output/'release.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', required=True, type=Path)
    parser.add_argument('--qualification', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(assemble(args.archives, args.qualification, args.output)))


if __name__ == '__main__':
    main()
