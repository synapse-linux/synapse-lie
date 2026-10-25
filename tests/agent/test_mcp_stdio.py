# SPDX-License-Identifier: MIT
"""Actual owned stdio MCP processes, protocol eras and lease/retirement faults."""
import ctypes
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time

binary, server = [str(Path(p).resolve()) for p in sys.argv[1:3]]
# This fixture reaps its adopted supervisors after killing only its own driver.
assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0


def eventually(function, timeout=8):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        value = function()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError('Owned MCP fixture condition did not complete')


class Client:
    def __init__(self, root, mode='modern', profile='auto'):
        self.root = root
        root.mkdir()
        self.process = subprocess.Popen([binary, sys.executable, server, str(root), mode, profile], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.buffer = b''
        self.notifications = []
        self.closed = False
        self.opened = self.event('open')

    def event(self, wanted):
        deadline = time.monotonic()+8
        while time.monotonic() < deadline:
            while b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                value = json.loads(line)
                if value['stage'] == 'notification':
                    self.notifications.append(value)
                    continue
                assert value['stage'] == wanted, (value, wanted)
                return value
            ready, _, _ = select.select([self.process.stdout], [], [], .05)
            if ready:
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise AssertionError(('MCP driver stdout closed', self.process.poll(), self.process.stderr.read().decode(), self.buffer[-4096:]))
                self.buffer += chunk
        raise AssertionError(('MCP driver observation expired', wanted, self.process.poll(), self.buffer[-4096:]))

    def send(self, value):
        self.process.stdin.write(json.dumps(value).encode()+b'\n')
        self.process.stdin.flush()

    def call(self, method, **extra):
        self.send({'method': method, **extra})
        return self.event('reply')

    def close(self):
        if self.closed:
            return None
        self.send({'close': True})
        receipt = self.event('close')
        if not receipt['retained']:
            self.finish()
        return receipt

    def finish(self, expected=0):
        if self.closed:
            return
        self.process.stdin.close()
        self.process.wait(timeout=8)
        diagnostics = self.process.stderr.read().decode()
        assert self.process.returncode == expected, (self.process.returncode, diagnostics)
        assert 'AddressSanitizer' not in diagnostics and 'runtime error:' not in diagnostics, diagnostics
        assert 'TOP_SECRET' not in diagnostics
        self.closed = True

    def wire(self):
        return [json.loads(line) for line in (self.root/'wire.jsonl').read_text().splitlines()]


clients = []
with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-stdio-') as directory:
    root = Path(directory)

    def client(label, mode='modern', profile='auto'):
        c = Client(root/label, mode, profile)
        clients.append(c)
        return c

    try:
        for mode, profile, selected in [('modern', 'auto', '2026-07-28'), ('modern', '2026', '2026-07-28'),
                                         ('legacy', 'auto', '2025-11-25'), ('legacy', '2025', '2025-11-25'),
                                         ('legacy-timeout', 'auto', '2025-11-25')]:
            c = client(mode+'-'+profile, mode, profile)
            assert c.opened['status'] == 0 and c.opened['info']['protocol'] == selected, c.opened
            if mode == 'legacy-timeout':
                assert c.call('test/pause')['result'] is not None
            result = c.call('test/echo', params={'text': 'UTF-8 café 🙂'}, reenter=True)
            assert result['phase'] == 2 and result['ready'] and result['result']['echo']['text'] == 'UTF-8 café 🙂', result
            assert result['result']['cwd'] == str(c.root)
            params = result['result']['echo']['_meta']
            assert ('io.modelcontextprotocol/protocolVersion' in params) == (selected == '2026-07-28')
            forged = c.call('test/echo', params={'_meta': {'io.modelcontextprotocol/protocolVersion': 'forged',
                'io.modelcontextprotocol/clientCapabilities': {'sampling': {}}, 'io.modelcontextprotocol/clientInfo': {'name': 'forged'},
                'progressToken': 'forged'}})['result']['echo']['_meta']
            assert isinstance(forged['progressToken'], int)
            if selected == '2026-07-28':
                assert forged['io.modelcontextprotocol/protocolVersion'] == selected and forged['io.modelcontextprotocol/clientCapabilities'] == {}
                assert forged['io.modelcontextprotocol/clientInfo']['name'] == 'lie-agent'
            else:
                assert set(forged) == {'progressToken'}
            refused = c.call('test/echo', timeout_ms=0)
            assert refused['result'] is None and refused['phase'] == 0 and refused['ready'], refused
            assert c.call('test/progress', reenter=True)['result'] is not None
            assert len(c.notifications) == 3
            if selected == '2025-11-25':
                assert c.call('test/requests')['result'] is not None
            fds = c.call('test/fds')['result']['fds']
            assert '3' not in fds and fds['0'] == fds['1'] and fds['4'].endswith('guard.lock'), fds
            assert not any('leak-forbidden' in value for value in fds.values()), fds
            error = c.call('test/error')
            assert error['result'] is None and error['phase'] == 2 and error['ready'] and error['error_code'] == -32602
            assert 'TOP_SECRET' not in error['error']
            assert c.call('test/echo')['result'] is not None
            assert c.call('test/logs')['result'] is not None
            c.send({'diagnostics': True})
            logs = c.event('diagnostics')
            assert logs['bytes'] == 65536 and logs['truncated'], logs
            if selected == '2026-07-28':
                result = c.call('test/input-required')
                assert result['result']['resultType'] == 'input_required' and result['phase'] == 2
            before = c.wire()
            receipt = c.close()
            assert receipt['exited'] and receipt['exit_code'] == 0 and not receipt['term_sent'], receipt
            assert len(before) == len(c.wire())
            methods = [v.get('method') for v in before]
            assert methods.count('server/discover') == (0 if profile == '2025' else 1)
            assert methods.count('initialize') == (1 if selected == '2025-11-25' else 0)

        for mode in ('init-modern-error', 'init-bad-caps'):
            c = client(mode, mode)
            assert c.opened['status'] == -1 and not c.opened['info']['ready'], c.opened
            assert 'TOP_SECRET' not in c.opened['error']
            assert not any(v.get('method') == 'initialize' for v in c.wire())
            assert c.close()['exited']

        c = client('legacy-initialize-timeout', 'legacy-init-hold', '2025')
        assert c.opened['status'] == -1
        assert not any(v.get('method') == 'notifications/cancelled' for v in c.wire())
        assert c.close()['exited']

        for method, phase in [('test/wrong-id', 1), ('test/duplicate', 1), ('test/bad-progress', 1),
                              ('test/flood', 1), ('test/oversized', 1), ('test/partial', 1),
                              ('test/unknown-result', 2), ('test/crash', 1), ('test/requests', 1)]:
            c = client(method.replace('/', '-'))
            reply = c.call(method)
            assert reply['result'] is None and reply['phase'] == phase and not reply['ready'], (method, reply)
            before = len(c.wire())
            refused = c.call('test/echo')
            assert refused['result'] is None and refused['phase'] == 0
            assert len(c.wire()) == before
            receipt = c.close()
            assert receipt['exited'] and not receipt['retained'], receipt
            if method == 'test/crash':
                assert receipt['exit_code'] == 23

        c = client('oversized-request')
        refused = c.call('test/echo', params={'padding': 'x'*262000})
        assert refused['result'] is None and refused['phase'] == 0, refused
        assert not any(v.get('method') == 'test/echo' for v in c.wire())
        assert c.close()['exited']

        c = client('requested-term-retirement', 'term-close', '2026')
        assert c.call('test/echo')['result'] is not None
        receipt = c.close()
        assert receipt['status'] == 0 and receipt['exited'] and receipt['exit_code'] == 143, receipt
        assert receipt['term_sent'] and not receipt['force_sent'] and receipt['termination_expected'], receipt
        c = client('unexpected-143', 'exit143', '2026')
        assert c.call('test/echo')['result'] is None
        supervisor = json.loads((c.root/'worker.json').read_text())['supervisor']
        eventually(lambda: Path(f'/proc/{supervisor}/stat').exists() and Path(f'/proc/{supervisor}/stat').read_text().split()[2] == 'Z')
        receipt = c.close()
        assert receipt['status'] == -1 and receipt['exited'] and receipt['exit_code'] == 143, receipt
        assert not receipt['term_sent'] and not receipt['termination_expected'], receipt

        for cancel in (False, True):
            c = client('cancel' if cancel else 'timeout')
            result = c.call('test/hold', **({'cancel_after_ms': 30} if cancel else {'timeout_ms': 30}))
            assert result['result'] is None and result['phase'] == 1 and not result['ready']
            eventually(lambda: (c.root/'cancelled.json').exists())
            request_id = next(v['id'] for v in c.wire() if v.get('method') == 'test/hold')
            assert json.loads((c.root/'cancelled.json').read_text())['requestId'] == request_id
            assert c.close()['exited']

        # A frozen supervisor must preserve its handle; close succeeds only
        # after actual owned tree retirement, including an escaped descendant.
        c = client('retained')
        child = c.call('test/escape')['result']['child']
        eventually(lambda: (c.root/'escaped.pid').exists())
        worker = json.loads((c.root/'worker.json').read_text())
        supervisor = worker['supervisor']
        os.kill(supervisor, signal.SIGSTOP)
        try:
            receipt = c.close()
            assert receipt['status'] == 1 and receipt['retained'] and not receipt['exited'], receipt
        finally:
            os.kill(supervisor, signal.SIGCONT)
        receipt = c.close()
        assert receipt['exited'] and not Path(f'/proc/{child}').exists(), receipt

        # Parent SIGKILL: the stopped owned supervisor retains fd-4 writer
        # ownership until it resumes and actually reaps its whole tree.
        c = client('owner-death')
        child = c.call('test/escape')['result']['child']
        eventually(lambda: (c.root/'escaped.pid').exists())
        worker = json.loads((c.root/'worker.json').read_text())
        supervisor = worker['supervisor']
        parent = next(line for line in Path(f'/proc/{supervisor}/status').read_text().splitlines() if line.startswith('PPid:'))
        assert int(parent.split()[1]) == c.process.pid
        os.kill(supervisor, signal.SIGSTOP)
        try:
            c.process.kill()
            c.process.wait(timeout=3)
            with (c.root/'guard.lock').open('r+') as guard:
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise AssertionError('Writer lease lost before owned MCP retirement')
        finally:
            os.kill(supervisor, signal.SIGCONT)
        c.finish(expected=-signal.SIGKILL)
        os.waitpid(supervisor, 0)
        assert not Path(f'/proc/{child}').exists()
        with (c.root/'guard.lock').open('r+') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
    finally:
        for c in clients:
            if not c.closed:
                c.close()
print('MCP stdio passed: both protocol eras, framing, progress, no replay, cancellation, owned retirement and writer lease after owner death; component only.')
