# SPDX-License-Identifier: MIT
"""Tiny CPU opaque-byte gzip/archive corruption controls; no model/GPU math."""
from pathlib import Path
import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import tarfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
ROOT = Path(__file__).resolve().parents[1]
if not a.output.resolve().is_relative_to(ROOT / 'evidence'):
    p.error('Parser fixtures must remain within this worktree private evidence')
a.output.mkdir(parents=True, exist_ok=False)
spec = importlib.util.spec_from_file_location('window_evidence_fixture', ROOT / 'tools/tensorfold-v061/window-shift-evidence.py')
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
record = {'scope': __doc__, 'exit_code': 125, 'errors': [], 'controls': []}


def control(name, refused, operation):
    failed = False
    try:
        operation()
    except (RuntimeError, OSError, EOFError, tarfile.TarError):
        failed = True
    record['controls'].append({'name': name, 'refused': failed, 'expected_refusal': refused})
    if failed != refused:
        raise RuntimeError('Actual parser refusal differs: ' + name)


def archive(kind):
    data = b'opaque witness'
    path = a.output / (kind + '.tar.gz')
    name = 'campaign/data.bin'
    manifest = {name: hashlib.sha256(data).hexdigest()}
    with tarfile.open(path, 'w:gz') as tf:
        member = tarfile.TarInfo(name)
        member.size = len(data)
        if kind in ('traversal', 'absolute', 'noncanonical'):
            member.name = {'traversal': '../escape', 'absolute': '/escape', 'noncanonical': './' + name}[kind]
            manifest = {member.name: manifest[name]}
        if kind == 'symlink':
            member.type = tarfile.SYMTYPE
            member.linkname = '/escape'
            member.size = 0
        if kind == 'oversize':
            member.size = 1024**3 + 1
            tf.fileobj.write(member.tobuf(format=tarfile.USTAR_FORMAT))
            tf.offset += 512
        elif kind != 'missing':
            if kind == 'hash':
                data = b'corrupt bytes!'
            tf.addfile(member, None if kind == 'symlink' else io.BytesIO(data))
            if kind == 'duplicate':
                tf.addfile(member, io.BytesIO(data))
    return e.unpack_archive(path, manifest, a.output / (kind + '-decoded'))


try:
    raw = b'\x00\x81\xff\x2aopaque'
    path = a.output / 'opaque.bin.gz'
    path.write_bytes(gzip.compress(raw, mtime=0))
    def good_raw():
        if e.raw_witness(path, len(raw)) != hashlib.sha256(raw).hexdigest():
            raise RuntimeError('Opaque bytes changed')
    control('complete-gzip', False, good_raw)
    control('raw-too-short', True, lambda: e.raw_witness(path, len(raw) + 1))
    control('raw-too-long', True, lambda: e.raw_witness(path, len(raw) - 1))
    control('raw-budget', True, lambda: e.raw_witness(path, 512 * 1024**2 + 1))
    corrupt = a.output / 'truncated.bin.gz'
    corrupt.write_bytes(path.read_bytes()[:-4])
    control('truncated-gzip', True, lambda: e.raw_witness(corrupt, len(raw)))
    corrupt = a.output / 'crc.bin.gz'
    value = bytearray(path.read_bytes())
    value[-8] ^= 1
    corrupt.write_bytes(value)
    control('gzip-crc', True, lambda: e.raw_witness(corrupt, len(raw)))
    control('complete-archive', False, lambda: archive('ordinary'))
    for kind in ('missing', 'duplicate', 'hash', 'traversal', 'absolute', 'noncanonical', 'symlink', 'oversize'):
        control('archive-' + kind, True, lambda kind=kind: archive(kind))
    record.update(exit_code=0, passing_controls=2, refusals=13, gpu_run=False, cpu_model_forward=False)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
(a.output / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
