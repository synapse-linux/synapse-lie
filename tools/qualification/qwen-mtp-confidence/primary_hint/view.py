#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe the temporary PLE extent mapping in isolation. No model payload I/O."""
import fcntl
import json
import os
from pathlib import Path
import struct
import sys
import time

# Linux x86_64 FICLONERANGE, same layout as row-backing/cold/private.inc.
CLONE_RANGE = 0x4020940D
OFFSET = 74879795200
LENGTH = 102400491520
OBSERVE = 37
DEVICE = Path('/sys/class/block/nvme0n1p2/stat')


def record(tag, **extra):
    start = time.monotonic_ns()
    counters = [int(x) for x in DEVICE.read_text().split()[:11]]
    return dict(tag=tag, start=start, end=time.monotonic_ns(), counters=counters, **extra)


def observe(tag):
    rows = []
    end = time.monotonic() + OBSERVE
    while time.monotonic() < end:
        rows.append(record(tag))
        time.sleep(0.1)
    rows.append(record(tag))
    return rows


def probe(source, arm):
    origin = os.fstat(source)
    volume = os.statvfs('.')
    if volume.f_bavail * volume.f_frsize < 32 * 1024**3:
        raise RuntimeError('Insufficient free space')
    rows = [record('before')]
    fd = os.open('.', os.O_TMPFILE | os.O_EXCL | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        if arm == 'B':
            fcntl.ioctl(fd, CLONE_RANGE, struct.pack('=qQQQ', source, OFFSET, LENGTH, OFFSET))
        view = os.fstat(fd)
        if (view.st_nlink or view.st_dev != origin.st_dev or view.st_ino == origin.st_ino
                or view.st_size != (OFFSET + LENGTH if arm == 'B' else 0)):
            raise RuntimeError('Wrong temporary inode')
        rows.append(record('opened', size=view.st_size, inode=view.st_ino,
                           device=view.st_dev, links=view.st_nlink))
        rows.extend(observe('held'))
    finally:
        os.close(fd)
    rows.append(record('closed'))
    rows.extend(observe('retired'))
    return rows


if __name__ == '__main__':
    arm, = sys.argv[1:]
    if arm not in ('A', 'B'):
        raise ValueError('Unknown arm')
    model = json.loads(Path('plan.json').read_bytes())['model_assets']['qwen_q4']
    with open(model['path'], 'rb', buffering=0) as source:
        st = os.fstat(source.fileno())
        if (dict(device=st.st_dev, inode=st.st_ino, bytes=st.st_size, mtime_ns=st.st_mtime_ns,
                 ctime_ns=st.st_ctime_ns) != model['stat'] or st.st_size < OFFSET + LENGTH
                or os.sysconf('SC_PAGE_SIZE') != 4096):
            raise RuntimeError('Source mismatch')
        print(json.dumps(probe(source.fileno(), arm), separators=(',', ':')))
