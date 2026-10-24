#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One bounded storage-layout qualification. Logical GGUF bytes stay read-only."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time


def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stat(path):
    s = os.stat(path)
    return dict(device=s.st_dev, inode=s.st_ino, bytes=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def mapping(path, start, length):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        position, end = start, start + length
        count = encoded = shared = covered = 0
        while position < end:
            buf = bytearray(32 + 256 * 56)
            struct.pack_into('=QQIIII', buf, 0, position, end-position, 0, 0, 256, 0)
            fcntl.ioctl(fd, 0xC020660B, buf, True)
            n = struct.unpack_from('=I', buf, 20)[0]
            if not 0 < n <= 256:
                raise RuntimeError('missing extent coverage')
            next_position = position
            for i in range(n):
                logical, physical, size = struct.unpack_from('=QQQ', buf, 32 + 56*i)
                flags = struct.unpack_from('=I', buf, 32 + 56*i + 40)[0]
                if not size or not physical or logical > next_position or logical+size <= position:
                    raise RuntimeError('invalid extent coverage')
                covered += max(0, min(end, logical+size)-max(start, logical))
                encoded += bool(flags & 8)
                shared += bool(flags & 8192)
                count += 1
                next_position = max(next_position, logical+size)
            if next_position <= position:
                raise RuntimeError('extent scan did not progress')
            position = next_position
        if covered != length:
            raise RuntimeError('incomplete range')
        return dict(offset=start, bytes=length, covered_bytes=covered,
                    extents=count, encoded_extents=encoded, shared_extents=shared)
    finally:
        os.close(fd)


def save(root, name, value):
    with (root/name).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')


def command(argv):
    print(json.dumps(dict(event='storage_command', argv=argv)), flush=True)
    subprocess.run(argv, check=True, timeout=900)


def fixture(root):
    path = root/'owned-compression-fixture.bin'
    # All regions have different, compressible bytes. No model data is used.
    with path.open('xb') as f:
        for i in range(32):
            f.write(hashlib.sha256(str(i).encode()).digest() * (1024*1024//32))
        f.flush()
        os.fsync(f.fileno())
    original = sha(path)
    command(['btrfs', 'filesystem', 'defragment', '-czstd', '-f', str(path)])
    before = [mapping(path, n << 20, size << 20) for n, size in [(0,8),(8,16),(24,8)]]
    if not all(x['encoded_extents'] for x in before):
        raise RuntimeError('fixture compression not reached')
    command(['btrfs', 'filesystem', 'defragment', '--nocomp', '-f',
             '-s', str(8 << 20), '-l', str(16 << 20), '--step', '4M', str(path)])
    after = [mapping(path, n << 20, size << 20) for n, size in [(0,8),(8,16),(24,8)]]
    if after[1]['encoded_extents'] or not after[0]['encoded_extents'] or not after[2]['encoded_extents']:
        raise RuntimeError('range decompression differs')
    if sha(path) != original:
        raise RuntimeError('fixture logical data changed')
    save(root, 'private-fixture-review.json', dict(passed=True, sha256=original,
         before=before, after=after, GPU_used=False, model_bytes_used=False))
    # This private 32 MiB test payload is the only fixture artifact removed.
    path.unlink()


def prepare(root, p):
    path = p['model_path']
    if stat(path) != p['model_before']:
        raise RuntimeError('source changed before storage preparation')
    before_map = mapping(path, p['offset'], p['length'])
    if before_map['shared_extents'] or not before_map['encoded_extents']:
        raise RuntimeError('unexpected initial source representation')
    start = time.monotonic()
    before_hash = sha(path)
    save(root, 'before-full-model-hash.json', dict(sha256=before_hash,
         seconds=time.monotonic()-start, stat=stat(path), mapping=before_map))
    if stat(path) != p['model_before']:
        raise RuntimeError('source changed while hashing')
    # The owner's requested no-duplication exception is limited to filesystem
    # extent layout of this exact ngram range. No userspace model write occurs.
    start = time.monotonic()
    command(['btrfs', 'filesystem', 'defragment', '--nocomp', '-f',
             '-s', str(p['offset']), '-l', str(p['length']), '--step', '64M', path])
    layout_seconds = time.monotonic()-start
    after_map = mapping(path, p['offset'], p['length'])
    if after_map['encoded_extents'] or after_map['shared_extents']:
        raise RuntimeError('original range still compressed or shared')
    start = time.monotonic()
    after_hash = sha(path)
    after = stat(path)
    if before_hash != after_hash:
        raise RuntimeError('original logical model bytes changed')
    for key in ('device', 'inode', 'bytes', 'mtime_ns'):
        if after[key] != p['model_before'][key]:
            raise RuntimeError('original identity or logical modification time changed')
    save(root, 'storage-review.json', dict(passed=True, source_after=after,
         source_before=p['model_before'], full_model_sha256=after_hash,
         verified_bytes=after['bytes'], layout_seconds=layout_seconds,
         after_hash_seconds=time.monotonic()-start, mapping_before=before_map,
         mapping_after=after_map, duplicate_created=False, precision_changed=False,
         runtime_model_read_only=True, existing_copies_retained_until_model_qualification=True))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    plan = json.loads((root/'plan.json').read_text())
    if sys.argv[2] == 'fixture':
        fixture(root)
    elif sys.argv[2] == 'prepare':
        prepare(root, plan)
    else:
        raise ValueError('unknown storage phase')
