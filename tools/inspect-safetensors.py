#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Inventory bounded Safetensors metadata without reading tensor payloads.

This is an audit helper, not a model loader or whole-checkpoint integrity proof.
Hugging Face cache symlinks are supported; both FD and path identities are checked.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct

HEADER_LIMIT = 4 * 1024 * 1024
TOTAL_LIMIT = 16 * 1024 * 1024
INDEX_LIMIT = 4 * 1024 * 1024
DTYPE_BYTES = {'BOOL': 1, 'U8': 1, 'I8': 1, 'U16': 2, 'I16': 2, 'F16': 2,
               'BF16': 2, 'F8_E4M3': 1, 'F8_E5M2': 1,
               'U32': 4, 'I32': 4, 'F32': 4, 'U64': 8, 'I64': 8, 'F64': 8}


def pairs(values):
    out = {}
    for key, value in values:
        if key in out:
            raise ValueError('Duplicate JSON key: ' + key)
        out[key] = value
    return out


def decode(raw):
    def invalid(value):
        raise ValueError('Non-finite JSON number: ' + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def identity(s):
    return {'device': s.st_dev, 'inode': s.st_ino, 'bytes': s.st_size,
            'mtime_ns': s.st_mtime_ns, 'ctime_ns': s.st_ctime_ns}


def read_metadata(path, limit, header=False):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('Metadata source must be a regular file')
        length = before.st_size
        data_offset = 0
        if header:
            prefix = os.pread(fd, 8, 0)
            if len(prefix) != 8:
                raise ValueError('Truncated Safetensors length')
            length = struct.unpack('<Q', prefix)[0]
            data_offset = 8
        if length > limit or length + data_offset > before.st_size:
            raise ValueError('Metadata byte limit or file boundary exceeded')
        # Never read beyond the declared header, even if the file has more bytes.
        raw = bytearray()
        while len(raw) < length:
            chunk = os.pread(fd, length - len(raw), data_offset + len(raw))
            if not chunk:
                raise ValueError('Truncated metadata')
            raw.extend(chunk)
        if identity(before) != identity(os.fstat(fd)) or identity(before) != identity(path.stat()):
            raise ValueError('Metadata source changed during inspection')
        return decode(raw), hashlib.sha256(raw).hexdigest(), length, identity(before)
    finally:
        os.close(fd)


def category(name):
    if '.ple_embedding.ngram_embedding.' in name:
        return 'ple_table'
    if '.mtp.' in name:
        return 'mtp'
    if name.startswith(('visual.', 'vision_tower.', 'model.visual.')):
        return 'vision'
    return 'other'


def inspect(root, tensor_headers=False):
    root = Path(root).resolve()
    index, digest, index_bytes, index_stat = read_metadata(root / 'model.safetensors.index.json', INDEX_LIMIT)
    weights = index.get('weight_map') if isinstance(index, dict) else None
    if not isinstance(weights, dict) or not weights or len(weights) > 100000:
        raise ValueError('Expected a bounded nonempty Safetensors weight_map')
    if any(not isinstance(n, str) or not n or not isinstance(f, str) or
           Path(f).name != f or not f.endswith('.safetensors') for n, f in weights.items()):
        raise ValueError('Invalid tensor name or nonlocal shard filename')
    names = sorted(set(weights.values()))
    if len(names) > 256:
        raise ValueError('Too many shards')
    out = {'schema': 'synapse-lie.safetensors-metadata.v1',
           'observed_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'snapshot': str(root), 'tensor_payload_read': False, 'whole_weight_hashes': False,
           'index_sha256': digest, 'index_stat': index_stat, 'index_bytes_read': index_bytes,
           'files': [], 'tensor_categories': {}, 'dtypes': {}, 'sample_tensors': []}
    if tensor_headers:
        out['tensor_headers'] = []
    total_headers, seen, sample_counts, total_payload = 0, set(), {}, 0
    for name in names:
        header, sha, size, before = read_metadata(root / name, min(HEADER_LIMIT, TOTAL_LIMIT - total_headers), True)
        total_headers += size
        if not isinstance(header, dict):
            raise ValueError('Safetensors header must be an object')
        spans = []
        count = 0
        for key, tensor in header.items():
            if key == '__metadata__':
                continue
            if key in seen or weights.get(key) != name or not isinstance(tensor, dict):
                raise ValueError('Tensor is duplicated or disagrees with the index')
            shape, offsets, dtype = tensor.get('shape'), tensor.get('data_offsets'), tensor.get('dtype')
            if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
                raise ValueError('Unsupported metadata dtype')
            if not isinstance(shape, list) or len(shape) > 16 or any(type(n) is not int or n < 0 or n > 2**63-1 for n in shape):
                raise ValueError('Invalid tensor shape')
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int for n in offsets):
                raise ValueError('Invalid tensor offsets')
            a, b = offsets
            if not 0 <= a <= b <= before['bytes'] - 8 - size or b - a != math.prod(shape) * DTYPE_BYTES[dtype]:
                raise ValueError('Tensor shape/offset/file extent mismatch')
            if a != b:
                spans.append((a, b))
            seen.add(key)
            count += 1
            kind = category(key)
            out['tensor_categories'][kind] = out['tensor_categories'].get(kind, 0) + b - a
            out['dtypes'][dtype] = out['dtypes'].get(dtype, 0) + b - a
            total_payload += b - a
            if sample_counts.get(kind, 0) < 4:
                out['sample_tensors'].append({'name': key, 'file': name, **tensor})
                sample_counts[kind] = sample_counts.get(kind, 0) + 1
            if tensor_headers:
                out['tensor_headers'].append({'name': key, 'file': name,
                                              'dtype': dtype, 'shape': shape})
        end = 0
        for a, b in sorted(spans):
            if a < end:
                raise ValueError('Overlapping tensor extents')
            end = b
        if identity((root / name).stat()) != before:
            raise ValueError('Shard identity changed during validation')
        out['files'].append({'name': name, 'stat': before, 'header_bytes': size,
                             'header_sha256': sha, 'tensor_count': count})
    if seen != set(weights):
        raise ValueError('Missing indexed tensors')
    if identity((root / 'model.safetensors.index.json').stat()) != index_stat:
        raise ValueError('Index changed during inspection')
    for item in out['files']:
        if identity((root / item['name']).stat()) != item['stat']:
            raise ValueError('Checkpoint shard changed during inspection')
    declared = index.get('metadata', {}).get('total_size')
    if declared is not None and (type(declared) is not int or declared != total_payload):
        raise ValueError('Index total_size mismatch')
    out.update(header_bytes_read=total_headers, tensor_count=len(seen), tensor_bytes=total_payload)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--tensor-headers', action='store_true',
                        help='include every tensor name, dtype, shape and shard without reading payloads')
    args = parser.parse_args()
    try:
        print(json.dumps(inspect(args.snapshot, tensor_headers=args.tensor_headers), indent=2))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        parser.exit(1, 'Metadata inspection failed: ' + str(exc) + '\n')


if __name__ == '__main__':
    main()
