# SPDX-License-Identifier: MIT
"""CPU-only observer-loss tests; no GPU, model, SSH or admission is performed."""
import errno
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from window_progress import WindowProgress


def child(directory, expected):
    progress = WindowProgress(directory)
    progress.emit(dict(event='admitted', synthetic_CPU_fixture=True))
    if sys.stdin.readline() != 'continue\n':
        raise RuntimeError('Missing fixture synchronization')
    result = subprocess.run([sys.executable, '-c',
                             'import sys;sys.exit(int(sys.argv[1]))', str(expected)])
    progress.emit(dict(event='case', actual_exit_code=result.returncode))
    progress.emit(dict(event='strong', passed=result.returncode == 0,
                       observer_error=progress.observer_error))
    (Path(directory) / 'fixture-result.json').write_text(json.dumps(dict(
        actual_child_exit=result.returncode, passed=result.returncode == 0,
        observer_error=progress.observer_error)) + '\n')
    return result.returncode


class ProgressTests(unittest.TestCase):
    def test_connected_observer_and_journal_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'console'
            fd = os.open(target, os.O_CREAT | os.O_WRONLY, 0o600)
            try:
                p = WindowProgress(tmp, fd)
                p.emit(dict(event='case', actual_exit_code=7))
                self.assertIsNone(p.observer_error)
            finally:
                os.close(fd)
            self.assertEqual(target.read_bytes(), p.path.read_bytes())
            self.assertEqual(json.loads(p.path.read_text())['actual_exit_code'], 7)

    def test_known_detached_observer_keeps_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = WindowProgress(tmp, None)
            p.emit(dict(event='case', actual_exit_code=0))
            self.assertEqual(json.loads(p.path.read_text())['event'], 'case')
            self.assertIsNone(p.observer_error)

    def disconnected_child(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
                                     '--observer-child', tmp, str(code)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, start_new_session=True)
            stat = Path('/proc') / str(proc.pid) / 'stat'
            start = int(stat.read_text().rsplit(') ', 1)[1].split()[19])
            try:
                with selectors.DefaultSelector() as ready:
                    ready.register(proc.stdout, selectors.EVENT_READ)
                    self.assertTrue(ready.select(5), 'Fixture did not reach its first event')
                first = json.loads(proc.stdout.readline())
                self.assertEqual(first['event'], 'admitted')
                proc.stdout.close()
                proc.stdin.write(b'continue\n')
                proc.stdin.flush()
                proc.stdin.close()
                self.assertEqual(proc.wait(timeout=5), code)
                self.assertEqual(proc.stderr.read(), b'')
                result = json.loads((Path(tmp) / 'fixture-result.json').read_text())
                self.assertEqual(result['actual_child_exit'], code)
                self.assertEqual(result['passed'], code == 0)
                self.assertEqual(result['observer_error']['errno'], errno.EPIPE)
                rows = [json.loads(x) for x in (Path(tmp) / 'keeper-progress.jsonl').read_text().splitlines()]
                self.assertEqual([x['event'] for x in rows],
                                 ['admitted', 'case', 'observer_disconnected', 'strong'])
                self.assertEqual(rows[1]['actual_exit_code'], code)
                self.assertEqual(rows[-1]['passed'], code == 0)
            finally:
                if proc.poll() is None:
                    self.assertEqual(int(stat.read_text().rsplit(') ', 1)[1].split()[19]), start)
                    self.assertEqual(os.getpgid(proc.pid), proc.pid)
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if not stream.closed:
                        stream.close()

    def test_real_observer_disconnect_preserves_success(self):
        self.disconnected_child(0)

    def test_real_observer_disconnect_preserves_child_exit7(self):
        self.disconnected_child(7)

    def test_short_console_writes_and_eintr_do_not_lose_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = WindowProgress(tmp, 123)
            actual = bytearray()
            first = True

            def write(fd, data):
                nonlocal first
                self.assertEqual(fd, 123)
                if first:
                    first = False
                    raise InterruptedError(errno.EINTR, 'fixture')
                actual.extend(data[:3])
                return min(3, len(data))

            with mock.patch('window_progress.os.write', side_effect=write):
                p.emit(dict(event='case', actual_exit_code=0))
            self.assertEqual(bytes(actual), p.path.read_bytes())
            self.assertIsNone(p.observer_error)

    def test_journal_failure_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = WindowProgress(tmp, None)
            p.path.mkdir()
            with self.assertRaises(IsADirectoryError):
                p.emit(dict(event='case', actual_exit_code=0))

    def test_invalid_records_leave_journal_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = WindowProgress(tmp, None)
            for value, error in (([], TypeError), (dict(value=float('nan')), ValueError),
                                 (dict(value='x' * 65536), ValueError)):
                with self.subTest(error=error):
                    with self.assertRaises(error):
                        p.emit(value)
                    self.assertFalse(p.path.exists())

    def test_zero_progress_console_is_recorded_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = WindowProgress(tmp, 123)
            with mock.patch('window_progress.os.write', return_value=0) as observer:
                p.emit(dict(event='first'))
                p.emit(dict(event='second'))
                self.assertEqual(observer.call_count, 1)
            self.assertEqual(p.observer_error['errno'], errno.EIO)
            rows = [json.loads(x) for x in p.path.read_text().splitlines()]
            self.assertEqual([x['event'] for x in rows], ['first', 'observer_disconnected', 'second'])


if __name__ == '__main__':
    if sys.argv[1:2] == ['--observer-child']:
        raise SystemExit(child(sys.argv[2], int(sys.argv[3])))
    unittest.main()
