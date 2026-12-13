# SPDX-License-Identifier: MIT
"""Observe pinned original PLE pages between processes, outside all model timers."""
import ctypes
import os
from pathlib import Path
import stat
import time


def sample_pages(asset, probe):
    """Linux mincore over an inaccessible private mapping. Never touch the payload."""
    libc = ctypes.CDLL(None, use_errno=True)
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    libc.mmap.argtypes = [pointer, size, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mmap.restype = pointer
    libc.mincore.argtypes = [pointer, size, ctypes.POINTER(ctypes.c_ubyte)]
    libc.mincore.restype = ctypes.c_int
    libc.munmap.argtypes = [pointer, size]
    libc.munmap.restype = ctypes.c_int
    page = os.sysconf('SC_PAGE_SIZE')
    base, length = probe['origin'], probe['length']
    if (page != 4096 or base < 0 or base % page or length <= 0 or length % page
            or base + length > asset['stat']['bytes']):
        raise ValueError('invalid range')
    groups = probe['groups']
    if set(groups) != {'prompt', 'decode'}:
        raise ValueError('unexpected groups')
    for indices in groups.values():
        if (not indices or any(type(i) is not int or not 0 <= i < length // page for i in indices)
                or indices != sorted(set(indices))):
            raise ValueError('invalid indices')

    def validate(s):
        if (not stat.S_ISREG(s.st_mode) or s.st_uid != os.geteuid() or
                dict(device=s.st_dev, inode=s.st_ino, bytes=s.st_size, mtime_ns=s.st_mtime_ns,
                     ctime_ns=s.st_ctime_ns) != asset['stat']):
            raise ValueError('file identity')

    def counter():
        return int(dict(line.split(': ', 1) for line in
                        Path('/proc/self/io').read_text().splitlines())['read_bytes'])

    path = Path(asset['path'])
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NOATIME | os.O_CLOEXEC)
    try:
        validate(os.fstat(fd))
        addr = libc.mmap(None, length, 0, 2, fd, base)  # PROT_NONE, MAP_PRIVATE
        if addr == pointer(-1).value:
            raise OSError(ctypes.get_errno(), 'mmap')
        try:
            bit = ctypes.c_ubyte()
            masks = {}
            start = time.monotonic_ns()
            prior = counter()
            for group, indices in groups.items():
                bits = bytearray()
                for n in indices:
                    if libc.mincore(addr + n * page, page, ctypes.byref(bit)):
                        raise OSError(ctypes.get_errno(), 'mincore')
                    bits.append(48 + (bit.value & 1))
                masks[group] = bits.decode('ascii')
            delta = counter() - prior
            elapsed = time.monotonic_ns() - start
        finally:
            if libc.munmap(addr, length):
                raise OSError(ctypes.get_errno(), 'munmap')
        validate(os.fstat(fd))
        validate(path.lstat())
        return dict(start_ns=start, elapsed_ns=elapsed, masks=masks, read_bytes_delta=delta)
    finally:
        os.close(fd)
