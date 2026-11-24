# SPDX-License-Identifier: MIT
"""Single-owner progress journal for bounded qualification keepers.

The journal is authoritative; console delivery is optional observation. Call
only at command boundaries, never inside measured inference. Emit the final
event before hashing the journal into a strong-closure receipt. The caller
owns the directory, observer descriptor, workloads and all retirement policy.
"""
import errno
import json
import os
from pathlib import Path


class WindowProgress:
    MAX_RECORD_BYTES = 65536

    def __init__(self, directory, observer_fd=1):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise ValueError('Progress directory must already exist')
        if observer_fd is not None and (type(observer_fd) is not int or observer_fd < 0):
            raise ValueError('Invalid progress observer descriptor')
        self.path = self.directory / 'keeper-progress.jsonl'
        self.observer_fd = observer_fd
        self.observer_error = None

    @classmethod
    def _encode(cls, value):
        if not isinstance(value, dict):
            raise TypeError('Progress record must be an object')
        data = (json.dumps(value, sort_keys=True, separators=(',', ':'),
                           allow_nan=False) + '\n').encode('utf-8')
        if len(data) > cls.MAX_RECORD_BYTES:
            raise ValueError('Progress record exceeds the byte bound')
        return data

    def _append(self, data):
        # Failure of the authoritative journal must propagate to the keeper.
        # No descriptor or output borrow survives this command-boundary call.
        with self.path.open('ab') as output:
            if output.write(data) != len(data):
                raise OSError(errno.EIO, 'Incomplete progress journal write')

    def emit(self, value):
        data = self._encode(value)
        self._append(data)
        if self.observer_fd is None:
            return
        offset = 0
        try:
            while offset < len(data):
                try:
                    written = os.write(self.observer_fd, data[offset:])
                except InterruptedError:
                    continue
                if written == 0:
                    raise OSError(errno.EIO, 'Observer write made no progress')
                offset += written
        except OSError as error:
            # A broken SSH/stdout receiver is not a model-command result.
            # Preserve the real observation fault and stop using that channel.
            self.observer_error = dict(event='observer_disconnected',
                                       errno=error.errno,
                                       delivered_prefix_bytes=offset)
            self.observer_fd = None
            self._append(self._encode(self.observer_error))
