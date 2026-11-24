# SPDX-License-Identifier: MIT
"""Export one exact immutable range into a new private unencoded file.

Qualification tool, not model conversion. No source or mount policy is changed.
The frozen caller owns admission, thermal supervision, deadline and retirement.
"""
import array
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import sys
import time

GETFLAGS = 0x80086601
SETFLAGS = 0x40086602
NOCOMP = 0x400
COMP = 0x4
NOCOW = 0x800000
FIEMAP = 0xC020660B
BLOCK = 8 * 1024 * 1024


def identity(fd):
    s = os.fstat(fd)
    assert stat.S_ISREG(s.st_mode)
    return dict(device=s.st_dev, inode=s.st_ino, bytes=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def flags(fd):
    value = array.array('L', [0])
    fcntl.ioctl(fd, GETFLAGS, value, True)
    return value[0]


def unencoded_extents(fd, length):
    """Require full allocated coverage; never infer encoding from st_blocks."""
    position = 0
    extents = []
    while position < length:
        count = 256
        buffer = bytearray(32 + count * 56)
        struct.pack_into('=QQIIII', buffer, 0, position, length-position, 1, 0, count, 0)
        fcntl.ioctl(fd, FIEMAP, buffer, True)
        mapped = struct.unpack_from('=I', buffer, 20)[0]
        assert 0 < mapped <= count, 'missing allocated extent'
        for i in range(mapped):
            logical, physical, size, _, _, extent_flags, _, _, _ = struct.unpack_from(
                '=QQQQQIIII', buffer, 32+i*56)
            # LAST, MERGED and SHARED are compatible. All flags indicating
            # unknown, delayed, encoded, encrypted, inline or unwritten data fail.
            assert not extent_flags & ~(0x1 | 0x1000 | 0x2000), 'unsupported extent flags'
            assert logical == position and physical > 0 and size > 0, 'extent gap/overlap'
            position = logical + size
            extents.append(dict(logical=logical, physical=physical,
                                bytes=size, flags=extent_flags))
        if extent_flags & 1:
            break
    assert position >= length and position-length < 4096
    return extents


def full_read(fd, size, offset):
    chunks = []
    done = 0
    while done < size:
        data = os.pread(fd, size-done, offset+done)
        if not data:
            raise EOFError('short immutable range')
        chunks.append(data)
        done += len(data)
    return b''.join(chunks)


def full_write(fd, data, offset):
    view = memoryview(data)
    while view:
        count = os.pwrite(fd, view, offset)
        if count <= 0:
            raise OSError('short private write')
        view = view[count:]
        offset += count


def export(source, expected, offset, length, destination):
    assert type(offset) is int and type(length) is int and offset >= 0 and length > 0
    assert offset <= expected['bytes'] and length <= expected['bytes']-offset
    start = time.monotonic()
    src = os.open(source, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    target = None
    try:
        assert identity(src) == expected, 'source identity changed'
        free = os.statvfs(destination.parent)
        assert free.f_bavail*free.f_frsize >= length + 16*1024**3, 'private capacity floor'
        target = os.open(destination, os.O_RDWR | os.O_CREAT | os.O_EXCL |
                         os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        prior_flags = flags(target)
        assert not prior_flags & NOCOW, 'inherited NOCOW is outside this scope'
        desired = (prior_flags | NOCOMP) & ~COMP
        fcntl.ioctl(target, SETFLAGS, array.array('L', [desired]), True)
        assert flags(target) == desired, 'private NOCOMP setting rejected'
        copied = hashlib.sha256()
        checkpoints = []
        for pos in range(0, length, BLOCK):
            data = full_read(src, min(BLOCK, length-pos), offset+pos)
            full_write(target, data, pos)
            copied.update(data)
            if (pos+len(data)) % (1024**3) == 0 or pos+len(data) == length:
                os.fsync(target)
                # Only the newly owned derivative is advised. Source cache,
                # original inode flags and global VM policy stay untouched.
                os.posix_fadvise(target, 0, pos+len(data), os.POSIX_FADV_DONTNEED)
                point = dict(phase='copy', bytes=pos+len(data), seconds=time.monotonic()-start)
                checkpoints.append(point)
                print(json.dumps(point), flush=True)
        copy_seconds = time.monotonic()-start
        os.fsync(target)
        extents = unencoded_extents(target, length)
        assert identity(src) == expected
        # Independent second source pass and a full destination read/byte
        # comparison. Hash equality alone is not the bit-equivalence gate.
        source_hash = hashlib.sha256()
        target_hash = hashlib.sha256()
        compare_start = time.monotonic()
        for pos in range(0, length, BLOCK):
            n = min(BLOCK, length-pos)
            original = full_read(src, n, offset+pos)
            duplicate = full_read(target, n, pos)
            if original != duplicate:
                raise ValueError('private byte mismatch at block '+str(pos))
            source_hash.update(original)
            target_hash.update(duplicate)
            if (pos+n) % (1024**3) == 0 or pos+n == length:
                os.posix_fadvise(target, 0, pos+n, os.POSIX_FADV_DONTNEED)
                point = dict(phase='compare', bytes=pos+n, seconds=time.monotonic()-compare_start)
                checkpoints.append(point)
                print(json.dumps(point), flush=True)
        assert copied.hexdigest() == source_hash.hexdigest() == target_hash.hexdigest()
        assert identity(src) == expected and flags(target) == desired
        os.fchmod(target, 0o400)
        os.fsync(target)
        backing_id = identity(target)
        assert backing_id['bytes'] == length
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return dict(passed=True, source_path=str(source), source_stat=expected,
                    source_offset=offset, bytes=length, backing_path=str(destination),
                    backing_stat=backing_id, copy_sha256=copied.hexdigest(),
                    source_range_sha256=source_hash.hexdigest(),
                    backing_sha256=target_hash.hexdigest(), byte_equality_verified=length,
                    original_metadata_unchanged=True, source_bytes_read=2*length,
                    target_bytes_written=length, target_bytes_read=length,
                    prior_private_flags=prior_flags, final_private_flags=desired,
                    extents=extents, unencoded_full_coverage=True,
                    copy_seconds=copy_seconds, compare_seconds=time.monotonic()-compare_start,
                    total_seconds=time.monotonic()-start, checkpoints=checkpoints,
                    GPU_used=False, model_inference=False, precision_changed=False,
                    original_or_mount_policy_changed=False, future_grant=False)
    finally:
        if target is not None:
            os.close(target)
        os.close(src)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    plan = json.loads((root/'plan.json').read_text())
    result = export(Path(plan['model_path']), plan['model_assets']['qwen']['stat'],
                    plan['table_offset'], plan['table_bytes'], root/'ple-exact.bin')
    with (root/'export-result.json').open('x') as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write('\n')
