# SPDX-License-Identifier: MIT
"""Raw C notification stream qualification with independent owned CPU peers."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import threading
import time

from mcp_subscription_fixture import Service, stream

binary, fixture = [str(Path(value).resolve()) for value in sys.argv[1:3]]
FILTER = {'toolsListChanged': True, 'resourceSubscriptions': ['reference://one']}


def eventually(function, timeout=8):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        value = function()
        if value:
            return value
        time.sleep(.005)
    raise AssertionError('Owned subscription fixture did not complete')


class Client:
    def __init__(self, root, transport, modern, mode='normal'):
        self.root, self.transport, self.modern = root, transport, modern
        root.mkdir()
        self.server = self.thread = None
        self.failures = []
        if transport == 'http':
            service = Service(root, modern, mode)
            failures = self.failures

            class Handler(BaseHTTPRequestHandler):
                protocol_version = 'HTTP/1.1'

                def log_message(self, *args):
                    pass

                def empty(self, status, body=b''):
                    self.send_response(status)
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_DELETE(self):
                    assert not modern
                    self.empty(405)

                def do_GET(self):
                    try:
                        assert not modern
                        assert self.headers['Mcp-Session-Id'] == 'owned-subscription'
                        assert self.headers['Mcp-Protocol-Version'] == '2025-11-25'
                        if mode in ('auth-401', 'expired-404'):
                            self.empty(401 if mode == 'auth-401' else 404)
                        elif mode == 'get-unsupported':
                            self.empty(405, b'GET is unavailable')
                        else:
                            stream(self, service)
                    except Exception as error:
                        failures.append(repr(error))
                        self.close_connection = True

                def do_POST(self):
                    try:
                        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                        method = request.get('method')
                        if modern:
                            assert self.headers['Mcp-Method'] == method
                            assert self.headers['Mcp-Protocol-Version'] == '2026-07-28'
                            assert not self.headers.get('Mcp-Session-Id')
                        elif method != 'initialize':
                            assert self.headers['Mcp-Session-Id'] == 'owned-subscription'
                        response = service.packet(request)
                        if response == 'listen':
                            if mode == 'auth-401':
                                self.empty(401)
                            else:
                                stream(self, service)
                        elif response is None:
                            self.empty(202)
                        elif method == 'test/wrong-stream':
                            self.send_response(200)
                            self.send_header('Content-Type', 'text/event-stream')
                            self.send_header('Connection', 'close')
                            self.end_headers()
                            notice = {'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed', 'params': {}}
                            self.wfile.write(b'data: '+json.dumps(notice).encode()+b'\n\ndata: '+json.dumps(response).encode()+b'\n\n')
                            self.wfile.flush()
                            self.close_connection = True
                        else:
                            raw = json.dumps(response).encode()
                            self.send_response(200)
                            self.send_header('Content-Type', 'application/json')
                            self.send_header('Content-Length', str(len(raw)))
                            if method == 'initialize':
                                self.send_header('Mcp-Session-Id', 'owned-subscription')
                            self.end_headers()
                            self.wfile.write(raw)
                    except (BrokenPipeError, ConnectionResetError):
                        self.close_connection = True
                    except Exception as error:
                        failures.append(repr(error))
                        self.close_connection = True

            self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .01})
            self.thread.start()
            arguments = ['--http', f'http://127.0.0.1:{self.server.server_port}/mcp', str(root), '-']
        else:
            arguments = [sys.executable, fixture, str(root), mode if modern else 'legacy-'+mode]
        self.process = subprocess.Popen([binary, *arguments, '2026' if modern else '2025'], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.buffer = b''
        self.notifications = []
        self.closed = False
        self.expected_server_exit = 0
        try:
            self.opened = self.event('open')
            assert self.opened['status'] == 0, self.opened
        except Exception:
            self.close()
            raise

    def event(self, wanted):
        end = time.monotonic()+8
        while time.monotonic() < end:
            while b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                value = json.loads(line)
                if value['stage'] == 'notification':
                    self.notifications.append(value)
                    if wanted == 'notification':
                        return value
                    continue
                assert value['stage'] == wanted, (value, wanted)
                assert 'TOP_SECRET' not in json.dumps(value), value
                return value
            if select.select([self.process.stdout], [], [], .05)[0]:
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise AssertionError(('Subscription driver exited', self.process.poll(), self.process.stderr.read().decode(), self.buffer))
                self.buffer += chunk
        raise AssertionError(('Subscription driver observation expired', wanted, self.buffer, self.failures))

    def send(self, value):
        self.process.stdin.write(json.dumps(value).encode()+b'\n')
        self.process.stdin.flush()

    def command(self, value, stage='listen'):
        self.send(value)
        return self.event(stage)

    def call(self, method, **extra):
        return self.command({'method': method, **extra}, 'reply')

    def fire(self, event, **extra):
        if event == 'disconnect' and self.transport == 'stdio':
            self.expected_server_exit = 23
        eventually(lambda: not (self.root/'event.json').exists())
        pending = self.root/'event.tmp'
        pending.write_text(json.dumps({'event': event, **extra}))
        pending.replace(self.root/'event.json')

    def pump(self, predicate):
        def check():
            result = self.command({'poll_ms': 10})
            return result if predicate(result) else None
        return eventually(check)

    def wire(self):
        return [json.loads(line) for line in (self.root/'wire.jsonl').read_text().splitlines()]

    def close(self):
        if self.closed:
            return
        try:
            receipt = self.command({'close': True}, 'close')
            assert receipt['status'] == (-1 if self.expected_server_exit else 0) and not receipt['retained'] and receipt['transport_closed'], receipt
            assert receipt['remote'] == (self.transport == 'http'), receipt
            assert receipt['exited'] == (self.transport == 'stdio'), receipt
            if self.expected_server_exit:
                assert receipt['exit_code'] == self.expected_server_exit, receipt
            self.process.stdin.close()
            self.process.wait(timeout=8)
            diagnostics = self.process.stderr.read().decode()
            assert self.process.returncode == 0, (self.process.returncode, diagnostics)
            assert 'AddressSanitizer' not in diagnostics and 'runtime error:' not in diagnostics, diagnostics
            assert 'TOP_SECRET' not in diagnostics, diagnostics
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=8)
            if self.server:
                self.server.shutdown()
                self.server.server_close()
                self.thread.join(timeout=8)
                assert not self.thread.is_alive()
            self.process.stdout.close()
            self.process.stderr.close()
            self.closed = True
        assert not self.failures, self.failures


clients = []
with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-subscription-') as directory:
    root = Path(directory)

    def client(transport, modern=True, mode='normal'):
        value = Client(root/f'{len(clients)}-{transport}-{modern}-{mode}', transport, modern, mode)
        clients.append(value)
        return value

    try:
        for transport in ('stdio', 'http'):
            for modern in (False, True):
                c = client(transport, modern)
                assert c.call('test/echo')['phase'] == 2
                active = c.command({'listen': FILTER})
                assert active['status'] == 0 and active['subscription']['state'] == 'active' and active['phase'] == 2, active
                assert c.command({'listen': FILTER})['status'] == -1
                refused = c.command({'poll_ms': 51})
                assert refused['status'] == -1 and refused['subscription']['state'] == 'active' and refused['phase'] == 2, refused
                if transport == 'http':
                    eventually(lambda: (c.root/'stream-opened').exists())
                for event, method in [('list', 'notifications/tools/list_changed'), ('resource', 'notifications/resources/updated')]:
                    before = len(c.notifications)
                    c.fire(event)
                    observed = c.pump(lambda _: len(c.notifications) == before+1)
                    assert observed['status'] == 0 and observed['phase'] == 2, observed
                    assert c.notifications[-1]['method'] == method
                c.send({'method': 'test/hold', 'reenter': True})
                eventually(lambda: (c.root/'ordinary-started').exists())
                if not modern:
                    c.fire('progress')
                    progress = c.event('notification')
                    assert progress['method'] == 'notifications/progress' and progress['params']['progress'] == 1, progress
                c.fire('list')
                try:
                    notice = c.event('notification')
                    assert notice['method'] == 'notifications/tools/list_changed'
                finally:
                    (c.root/'release').touch()
                result = c.event('reply')
                assert result['phase'] == 2 and result['result']['echo'] == 'test/hold', result
                assert sum(record.get('method') == 'test/hold' for record in c.wire()) == 1
                if not modern and transport == 'http':
                    before = len(c.notifications)
                    c.fire('progress')
                    eventually(lambda: not (c.root/'event.json').exists())
                    late = c.command({'poll_ms': 50})
                    assert late['status'] == 0 and late['subscription']['state'] == 'active' and len(c.notifications) == before, late
                stopped = c.command({'unlisten': True})
                assert stopped['status'] == 0 and stopped['subscription']['state'] == 'inactive' and stopped['phase'] == 2, stopped
                if transport == 'http':
                    eventually(lambda: (c.root/'stream-closed').exists())
                    if modern:
                        assert not any(record.get('method') == 'notifications/cancelled' for record in c.wire())
                elif modern:
                    eventually(lambda: (c.root/'cancelled.json').exists())
                    assert json.loads((c.root/'cancelled.json').read_text())['requestId'] == active['subscription']['request_id']
                if not modern:
                    assert sum(record.get('method') == 'resources/subscribe' for record in c.wire()) == 1
                    assert sum(record.get('method') == 'resources/unsubscribe' for record in c.wire()) == 1
                assert c.call('test/echo')['result']['echo'] == 'test/echo'
                c.close()

            for mode in ('before-ack', 'wrong-id', 'expanded', 'bad-ack', 'missing-ack'):
                c = client(transport, mode=mode)
                result = c.command({'listen': FILTER, 'timeout_ms': 150})
                assert result['status'] == -1 and result['subscription']['state'] == 'failed', (mode, result)
                assert not c.notifications
                c.close()
            c = client(transport, mode='unsupported')
            result = c.command({'listen': FILTER})
            assert result['status'] == 0 and result['subscription']['state'] == 'unsupported', result
            assert result['subscription']['error_code'] == -32601
            assert c.call('test/echo')['result']['echo'] == 'test/echo'
            c.close()

            for event in ('bad-id', 'unrequested', 'bad-json', 'disconnect', 'duplicate-ack', 'null-id', 'missing-meta',
                          'end-type', 'end-input', 'end-id', 'end-meta', 'error-meta'):
                c = client(transport)
                assert c.command({'listen': FILTER})['subscription']['state'] == 'active'
                c.fire(event)
                result = c.pump(lambda value: value['status'] == -1)
                assert result['subscription']['state'] == 'failed', (event, result)
                if transport == 'http':
                    assert c.call('test/echo')['result']['echo'] == 'test/echo'
                c.close()

            c = client(transport, mode='subset')
            result = c.command({'listen': FILTER})
            assert result['status'] == 0 and result['subscription']['notifications'] == {'toolsListChanged': True}, result
            c.fire('resource')
            assert c.pump(lambda value: value['status'] == -1)['subscription']['state'] == 'failed'
            c.close()
            c = client(transport)
            first = c.command({'listen': FILTER})
            c.fire('end')
            assert c.pump(lambda value: value['subscription']['state'] == 'ended')['status'] == 0
            assert c.call('test/echo')['result']['echo'] == 'test/echo'
            second = c.command({'listen': FILTER})
            assert second['status'] == 0 and second['subscription']['request_id'] > first['subscription']['request_id'], second
            c.close()
            c = client(transport)
            before = len(c.wire())
            for invalid in ({'toolsListChanged': 'yes'}, {'unknown': True}, {'resourceSubscriptions': ['reference://one', 'reference://one']},
                            {'resourceSubscriptions': ['relative/path']}):
                refused = c.command({'listen': invalid})
                assert refused['status'] == -1 and refused['subscription']['state'] == 'inactive', refused
            assert len(c.wire()) == before
            c.close()
            c = client(transport, mode='missing-ack')
            assert c.call('test/echo')['phase'] == 2
            cancelled = c.command({'listen': FILTER, 'cancel_after_ms': 30})
            assert cancelled['status'] == -1 and cancelled['subscription']['state'] == 'failed' and cancelled['phase'] == 2, cancelled
            assert 'cancelled' in cancelled['error']
            assert c.command({'unlisten': True})['status'] == 0
            assert c.call('test/echo')['result']['echo'] == 'test/echo'
            assert sum(record.get('method') == 'subscriptions/listen' for record in c.wire()) == 1
            c.close()

        c = client('http')
        assert c.command({'listen': FILTER})['status'] == 0
        invalid = c.call('test/wrong-stream')
        assert invalid['result'] is None and invalid['phase'] == 1 and not invalid['ready'], invalid
        assert not c.notifications
        c.close()
        for modern, mode in ((False, 'auth-401'), (False, 'expired-404'), (True, 'auth-401')):
            c = client('http', modern, mode)
            result = c.command({'listen': FILTER})
            assert result['status'] == -1 and result['subscription']['state'] == 'failed' and not result['ready'], result
            assert c.call('test/echo')['result'] is None
            assert not any(record.get('method') == 'test/echo' for record in c.wire())
            c.close()

        for transport in ('stdio', 'http'):
            c = client(transport, False)
            assert c.command({'listen': FILTER})['status'] == 0
            c.fire('zero-progress')
            result = c.pump(lambda value: value['status'] == -1)
            assert result['subscription']['state'] == 'failed', result
            assert not c.notifications
            c.close()

        c = client('stdio', mode='late')
        assert c.command({'listen': FILTER})['status'] == 0
        assert c.command({'unlisten': True})['status'] == 0
        assert c.call('test/echo')['result']['echo'] == 'test/echo'
        assert not c.notifications
        c.close()
        for mode in ('unsupported', 'get-unsupported'):
            c = client('http', False, mode)
            result = c.command({'listen': FILTER})
            assert result['status'] == 0 and result['subscription']['state'] == 'unsupported', result
            assert c.call('test/echo')['result']['echo'] == 'test/echo'
            c.close()
        for transport in ('stdio', 'http'):
            c = client(transport, False)
            assert c.command({'listen': FILTER})['status'] == 0
            for index in range(12):
                if index == 0 and transport == 'stdio':
                    delayed = threading.Timer(.025, c.fire, args=('ping',), kwargs={'index': index})
                    delayed.start()
                    assert c.command({'poll_ms': 50})['status'] == 0
                    delayed.join(timeout=1)
                    assert not delayed.is_alive()
                else:
                    c.fire('sampling' if index == 11 else 'ping', index=index)
                def received(_):
                    path = c.root/'reply-count'
                    return path.exists() and path.read_text() == str(index+1)
                assert c.pump(received)['status'] == 0
            replies = [value for value in c.wire() if not value.get('method')]
            assert len(replies) == 12 and all('result' in value for value in replies[:11])
            assert replies[11]['error']['code'] == -32601
            assert c.call('test/echo')['result']['echo'] == 'test/echo'
            c.close()
    finally:
        for c in clients:
            c.close()

print('Raw MCP notification streams: both protocol eras/transports, idle and overlapping delivery, ACK/filter/ID validation, bounded failures, cancellation, retirement and legacy replies passed')
