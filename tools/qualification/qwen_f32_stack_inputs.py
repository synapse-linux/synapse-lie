# SPDX-License-Identifier: MIT
"""Copy two bounded, original-F32 diagnostic stacks without changing values.

Not a model converter or admission runner. The owning qualification window must
authorize the original-file read first. Reuse the shared bounded GGUF catalog
reader, pin its source, and check the exact model identity/catalog/tensor bytes.
Never invoke this against a model while another window owns that device/model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import stat
import struct

SCHEMA = 'lie.original-f32-stack-inputs.v1'
LIMIT = 32 * 1024 * 1024
CHUNK = 512 * 1024
FIELDS = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns', 'st_atime_ns')
STACKS = {
    'router': (('blk.0.ffn_gate_inp.weight', (2560, 512)),
               ('blk.0.ffn_gate_inp_shexp.weight', (2560,))),
    'alpha-beta': (('blk.0.ssm_alpha.weight', (2560, 48)),
                   ('blk.0.ssm_beta.weight', (2560, 48))),
}
PAYLOAD_BYTES = 6_236_160


def identity(value):
    return {key: getattr(value, key) for key in FIELDS}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def validate(plan):
    if plan.get('schema') != SCHEMA:
        raise ValueError('Unsupported original-F32 stack input plan')
    if plan.get('payload_bytes') != PAYLOAD_BYTES:
        raise ValueError('Unexpected payload budget')
    if not 0 < plan.get('catalog_bytes', 0) <= LIMIT:
        raise ValueError('Invalid bounded catalog extent')
    if set(plan.get('model_identity', {})) != set(FIELDS):
        raise ValueError('Complete original-file identity is required')
    rows = plan.get('tensors', [])
    expected = {name: shape for stack in STACKS.values() for name, shape in stack}
    if len(rows) != len(expected) or {row.get('name') for row in rows} != set(expected):
        raise ValueError('Exactly the four frozen original tensors are required')
    for row in rows:
        shape = expected[row['name']]
        count = 1
        for value in shape:
            count *= value
        if row.get('type') != 0 or row.get('shape') != list(shape) or row.get('bytes') != count * 4:
            raise ValueError('Original-F32 tensor geometry differs')
        if type(row.get('offset')) is not int or row['offset'] < 0 or row['offset'] % 4:
            raise ValueError('Invalid original tensor offset')
        pin = row.get('sha256', '')
        if len(pin) != 64 or any(c not in '0123456789abcdef' for c in pin):
            raise ValueError('Original tensor SHA256 is required')
    return {row['name']: row for row in rows}


def extract(plan, catalog_reader, destination):
    """Only raw finite F32 copies; caller supplies the pinned existing reader."""
    wanted = validate(plan)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError('Diagnostic destination must be new')
    fd = os.open(plan['model_path'], os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NOATIME)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or identity(before) != plan['model_identity']:
            raise ValueError('Original model identity differs')
        with os.fdopen(os.dup(fd), 'rb') as stream:
            catalog = catalog_reader(stream)
        if catalog['catalog_end'] != plan['catalog_bytes']:
            raise ValueError('Original catalog extent differs')
        header = os.pread(fd, plan['catalog_bytes'], 0)
        if len(header) != plan['catalog_bytes'] or digest(header) != plan['catalog_sha256']:
            raise ValueError('Original catalog SHA256 differs')
        actual = {row['name']: row for row in catalog['tensors']}
        if len(actual) != len(catalog['tensors']):
            raise ValueError('Duplicate original catalog tensor')
        extents = []
        for name, row in wanted.items():
            source = actual.get(name)
            if source is None or (source['type'], source['ne'], source['offset']) != (0, row['shape'], row['offset']):
                raise ValueError('Frozen tensor disagrees with original catalog')
            start = catalog['data_offset'] + row['offset']
            end = start + row['bytes']
            if start < catalog['data_offset'] or end > before.st_size:
                raise ValueError('Original tensor exceeds file extent')
            extents.append((start, end))
        extents.sort()
        if any(left[1] > right[0] for left, right in zip(extents, extents[1:])):
            raise ValueError('Original selected tensors overlap')
        destination.mkdir()
        copied, stacks = 0, []
        for role, parts in STACKS.items():
            filename = role + '.original-f32.bin'
            stack_hash = hashlib.sha256()
            with (destination / filename).open('xb') as target:
                for name, _shape in parts:
                    row = wanted[name]
                    piece_hash = hashlib.sha256()
                    for offset in range(0, row['bytes'], CHUNK):
                        size = min(CHUNK, row['bytes'] - offset)
                        raw = os.pread(fd, size, catalog['data_offset'] + row['offset'] + offset)
                        if len(raw) != size:
                            raise ValueError('Truncated original tensor')
                        # Inspect IEEE exponent bits without rounding/casting values.
                        if any((bits & 0x7f800000) == 0x7f800000 for (bits,) in struct.iter_unpack('<I', raw)):
                            raise ValueError('Nonfinite original F32 input')
                        if target.write(raw) != len(raw):
                            raise OSError('Short diagnostic input write')
                        piece_hash.update(raw)
                        stack_hash.update(raw)
                        copied += len(raw)
                    if piece_hash.hexdigest() != row['sha256']:
                        raise ValueError('Original tensor payload SHA256 differs')
            stacks.append(dict(role=role, filename=filename, sha256=stack_hash.hexdigest(),
                               bytes=(destination / filename).stat().st_size,
                               source_tensors=[name for name, _shape in parts]))
        if copied != PAYLOAD_BYTES:
            raise ValueError('Incomplete bounded original payload')
        if identity(os.fstat(fd)) != identity(before) or identity(os.stat(plan['model_path'], follow_symlinks=False)) != identity(before):
            raise ValueError('Original model identity changed during extraction')
    finally:
        os.close(fd)
    result = dict(schema=SCHEMA, passed=True, model_identity=identity(before),
                  catalog_sha256=plan['catalog_sha256'], stacks=stacks,
                  original_tensor_payload_bytes_read=copied, value_conversion=False,
                  full_model_hash=False, GPU_used=False, model_inference=False,
                  numerical_or_quality_or_performance_qualified=False, future_grant=False)
    with (destination / 'inputs.json').open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--catalog-reader', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    reader = args.catalog_reader
    if not reader.is_file() or reader.is_symlink() or reader.stat().st_size > LIMIT:
        parser.error('A bounded regular existing catalog reader is required')
    if digest(reader.read_bytes()) != plan['catalog_reader_sha256']:
        parser.error('Catalog reader SHA256 differs')
    catalog = runpy.run_path(str(reader))['catalog']
    print(json.dumps(extract(plan, catalog, args.output), indent=2))


if __name__ == '__main__':
    main()
