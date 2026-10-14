# SPDX-License-Identifier: MIT
"""Verify every deferred-flow evidence archive member without extraction."""
from pathlib import Path
import argparse
import hashlib
import json
import tarfile
import time

COLLECTIONS = {
    'qualification': 'native-deferred-flow-qualification-collection-r1',
    'native': 'native-deferred-flow-state-native-collection-r1',
    'original': 'native-deferred-flow-state-original-collection-r1',
    'performance': 'native-deferred-flow-performance-collection-r1',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(archive, expected, downloaded, postflight):
    if any(value['exit_code'] for value in (expected, downloaded, postflight)):
        raise RuntimeError('Collection, postflight or transport was not verified')
    if (expected['arm'] != postflight['arm']
            or any(value.get('production_files_verified') != 200 for value in (expected, postflight))):
        raise RuntimeError('Deferred source/arm binding differs')
    for key in ('compiled_source_manifest_sha256', 'qualified_artifacts_sha256',
                'preceding_artifacts_sha256', 'files_verified'):
        if expected[key] != postflight[key]:
            raise RuntimeError('Postflight binding differs: ' + key)
    for value in (expected, postflight):
        if value.get('conversion_one_to_one_accepted') is not False or value.get('performance_accepted') is not False:
            raise RuntimeError('Archive verification cannot establish complete engine/performance acceptance')
        if not all(value[key] for key in ('reference_stopped', 'reference_configuration_preserved', 'gpu_free')):
            raise RuntimeError('Retirement/reference postflight is incomplete')
    sha = digest(archive)
    if any(sha != value['archive_sha256'] or archive.stat().st_size != value['archive_bytes']
           for value in (expected, downloaded, postflight)):
        raise RuntimeError('Downloaded immutable archive changed')
    seen = set()
    total = 0
    with tarfile.open(archive, 'r|gz') as tf:
        for member in tf:
            path = Path(member.name)
            if (not member.isfile() or path.is_absolute() or '..' in path.parts
                    or member.name in seen or member.name not in expected['files']):
                raise RuntimeError('Unexpected archive member: ' + member.name)
            h = hashlib.sha256()
            size = 0
            with tf.extractfile(member) as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    size += len(block)
                    h.update(block)
            if size != member.size or h.hexdigest() != expected['files'][member.name]:
                raise RuntimeError('Archived member changed: ' + member.name)
            seen.add(member.name)
            total += size
    if seen != set(expected['files']) or len(seen) != expected['files_verified']:
        raise RuntimeError('Archived member coverage differs')
    return dict(members_verified=len(seen), uncompressed_bytes=total,
                archive_sha256=sha, archive_bytes=archive.stat().st_size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=tuple(COLLECTIONS), required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[2] / 'evidence' / COLLECTIONS[a.arm]
    out = root / 'archive'
    meta = root / 'metadata-r1' / 'raw'
    proof = dict(exit_code=125, errors=[], started_ns=time.time_ns(),
                 command=['python3', '-B', 'tools/tensorfold-v061/verify-deferred-flow-archive.py', '--arm', a.arm],
                 scope='Every owned downloaded tar member SHA-256, size and name; no extraction or model inference')
    try:
        load = lambda path: json.loads(path.read_text())
        proof.update(verify(out / 'evidence.tar.gz', load(meta / 'verification.json'),
                            load(out / 'download-receipt.json'), load(meta / 'postflight.json')))
        proof['exit_code'] = 0
    except BaseException as error:
        proof['errors'].append(dict(type=type(error).__name__, message=str(error)))
    finally:
        proof['ended_ns'] = time.time_ns()
        with (out / 'members-verification.json').open('x') as handle:
            handle.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof))
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
