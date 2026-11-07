# SPDX-License-Identifier: MIT
"""Private saved-data helpers for the original Mini/Harbor session."""
import datetime
import hashlib
import json
import os
from pathlib import Path


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    path = Path(path)
    assert path.is_file() and not path.is_symlink() and path.stat().st_size < 32*1024**2
    return json.loads(path.read_text())


def save(path, value, exclusive=False):
    with Path(path).open('x' if exclusive else 'w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
