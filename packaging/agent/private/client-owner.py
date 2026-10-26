#!/usr/bin/python3
# SPDX-License-Identifier: MIT
"""Own one Docker terminal client. The C/tmux session owner is a separate group."""
import fcntl
import json
import os
from pathlib import Path
import signal
import stat
import sys
import time

KEY = 'LIE_AGENT_PRIVATE_CLIENT_NONCE'
LIMIT = 4096


def process(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return {'state': fields[0], 'group': int(fields[2]),
                'session': int(fields[3]), 'ticks': int(fields[19])}
    except FileNotFoundError:
        return None


def save(fd, value):
    raw = (json.dumps(value)+'\n').encode()
    os.lseek(fd, 0, os.SEEK_SET)
    if os.write(fd, raw) != len(raw):
        raise OSError("Short private client record write")
    os.ftruncate(fd, len(raw))
    os.fsync(fd)


def load(fd):
    if os.fstat(fd).st_size > LIMIT:
        raise ValueError('Private client record exceeds its limit')
    os.lseek(fd, 0, os.SEEK_SET)
    return json.loads(os.read(fd, LIMIT+1))


def locked(path):
    # Only the host creates tickets. A late Docker start after revocation must fail.
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        os.close(fd)
        raise ValueError('Private client record ownership is invalid')
    end = time.monotonic()+10
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= end:
                os.close(fd)
                raise TimeoutError('Private client admission remains pending')
            time.sleep(.02)


def unlink_owned(path, fd):
    a, b = os.stat(path, follow_symlinks=False), os.fstat(fd)
    if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
        raise ValueError('Private client ticket changed')
    os.unlink(path)


def main():
    action, raw_path, nonce, binary, *arguments = sys.argv[1:]
    path = Path(raw_path)
    if action not in ('start', 'retire') or not path.is_absolute() or len(nonce) != 36:
        raise ValueError('Invalid private client request')
    try:
        fd = locked(path)
    except FileNotFoundError:
        if action == 'retire':
            return
        raise
    try:
        record = load(fd)
        if record.get('nonce') != nonce:
            raise ValueError('Private client nonce does not match')
        if action == 'start':
            if record.get('state') != 'pending' or not arguments:
                raise ValueError('Private client admission is revoked')
            pid = os.getpid()
            current = process(pid)
            if current['group'] != pid or current['session'] != pid or not os.isatty(0):
                raise ValueError('Docker terminal client has no isolated process group')
            save(fd, dict(record, state='active', pid=pid, ticks=current['ticks'], binary=binary))
            os.environ[KEY] = nonce
            # The lock closes atomically with exec. Retirement cannot inspect a
            # half-written ticket or signal Python before the exec boundary.
            os.execve(binary, arguments, os.environ)
        pid = record.get('pid')
        if record.get('state') not in ('pending', 'active', 'closed'):
            raise ValueError('Invalid private client state')
        if record['state'] == 'active':
            if type(pid) is not int or pid <= 1 or type(record.get('ticks')) is not int or record.get('binary') != binary:
                raise ValueError('Invalid private client identity')
            current = process(pid)
            if current and current['ticks'] == record['ticks'] and current['state'] != 'Z':
                allowed = {str(Path(binary).resolve()), str(Path(arguments[0]).resolve())} if arguments else {str(Path(binary).resolve())}
                executable = str(Path(f'/proc/{pid}/exe').resolve(strict=True))
                environment = Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
                if (current['group'] != pid or current['session'] != pid or
                    executable not in allowed or (KEY+'='+nonce).encode() not in environment):
                    raise ValueError('Private client ownership could not be verified; no process signalled')
                # A pidfd binds the signal to this process instance even if a
                # PID exits/reuses between verification and signal delivery.
                try:
                    target = os.pidfd_open(pid)
                except ProcessLookupError:
                    target = None
                if target is not None:
                    try:
                        pinned = process(pid)
                        if pinned and pinned["ticks"] == record["ticks"]:
                            try:
                                signal.pidfd_send_signal(target, signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                    finally:
                        os.close(target)
                end = time.monotonic()+10
                while time.monotonic() < end:
                    current = process(pid)
                    if not current or current['ticks'] != record['ticks'] or current['state'] == 'Z':
                        break
                    time.sleep(.02)
                else:
                    raise TimeoutError('Private client retirement remains pending')
        save(fd, dict(record, state='closed'))
        # Any already-open late starter reads closed under the same lock. A
        # later open fails because start never creates a missing ticket.
        unlink_owned(path, fd)
    finally:
        os.close(fd)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, TimeoutError) as error:
        print('Private terminal client: '+str(error), file=sys.stderr)
        raise SystemExit(4)
