# SPDX-License-Identifier: MIT
"""Actual C libcurl MCP component against owned HTTP/TLS protocol oracles."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import json
import os
from pathlib import Path
import select
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time

binary = str(Path(sys.argv[1]).resolve())
records, failures, pending, disconnected = [], [], {}, set()
record_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def reply(self, request, value, status=200, sse=False, extra=()):
        modern = not self.path.startswith('/legacy')
        body = {'jsonrpc': '2.0', 'id': request['id'], 'result': {'resultType': 'complete', **value} if modern else value}
        raw = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'text/event-stream' if sse else 'application/json')
        if not sse:
            self.send_header('Content-Length', str(len(raw)))
        self.send_header('Connection', 'close')
        for key, value in extra:
            self.send_header(key, value)
        self.end_headers()
        if sse:
            prefix = b'\xef\xbb\xbf: owned keepalive\r\nid: ignored\r\nretry: 10\r\ndata:\r\n\r\n'
            token = request['params']['_meta']['progressToken']
            notice = {'jsonrpc': '2.0', 'method': 'notifications/progress', 'params': {'progressToken': token, 'progress': 1}}
            split = raw.index(b',')+1
            data = prefix+b'data: '+json.dumps(notice).encode()+b'\r\n\r\nevent: message\r\ndata: '+raw[:split]+b'\r\ndata: '+raw[split:]+b'\r\n\r\n'
        else:
            data = raw
        for i in range(0, len(data), 7):
            self.wfile.write(data[i:i+7])
        self.wfile.flush()
        self.close_connection = True

    def empty(self, status=202):
        self.send_response(status)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_DELETE(self):
        with record_lock:
            records.append({'path': self.path, 'verb': 'DELETE', 'headers': dict(self.headers), 'body': None})
        self.empty(405 if 'delete405' in self.path else 204)

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            with record_lock:
                records.append({'path': self.path, 'verb': 'POST', 'headers': dict(self.headers), 'body': body})
            method = body.get('method')
            legacy = self.path.startswith('/legacy')
            if 'auth-fail' in self.path:
                self.send_response(401)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            assert self.headers.get('Authorization') == 'Bearer owned-test-secret', dict(self.headers)
            assert 'application/json' in self.headers['Accept'] and 'text/event-stream' in self.headers['Accept']
            assert not self.headers.get('Last-Event-ID')
            if not method:
                event = pending[(self.path, str(body['id']))]
                if body['id'] == 'server-ping':
                    assert body['result'] == {}
                else:
                    assert body['error']['code'] == -32601
                assert self.headers['Mcp-Session-Id'] == 'session-'+self.path[1:]
                event.set()
                self.empty()
                return
            if method == 'server/discover':
                assert self.headers['Mcp-Method'] == method
                assert self.headers['Mcp-Protocol-Version'] == '2026-07-28'
                if legacy:
                    self.send_response(400)
                    self.send_header('Content-Type', 'text/html')
                    raw = b'Legacy initialize required'
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif 'modern-error' in self.path:
                    raw = json.dumps({'jsonrpc': '2.0', 'error': {'code': -32022, 'message': 'TOP_SECRET', 'data': {'supported': ['2025-11-25']}}}).encode()
                    self.send_response(400)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.reply(body, {'supportedVersions': ['2026-07-28'], 'capabilities': {'tools': {}, 'resources': {}, 'prompts': {}}}, sse='sse' in self.path)
                return
            if method == 'initialize':
                assert legacy and body['params']['protocolVersion'] == '2025-11-25'
                self.reply(body, {'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}, 'resources': {}, 'prompts': {}},
                                 'serverInfo': {'name': 'owned-http-fixture', 'version': '0.1.0'}},
                           sse='sse' in self.path, extra=[('Mcp-Session-Id', 'session-'+self.path[1:])])
                return
            if legacy:
                assert self.headers['Mcp-Protocol-Version'] == '2025-11-25'
                assert self.headers['Mcp-Session-Id'] == 'session-'+self.path[1:]
                assert not self.headers.get('Mcp-Method')
            else:
                assert not self.headers.get('Mcp-Session-Id')
                assert self.headers['Mcp-Method'] == method
                meta = body['params']['_meta']
                assert self.headers['Mcp-Protocol-Version'] == meta['io.modelcontextprotocol/protocolVersion'] == '2026-07-28'
                assert meta['io.modelcontextprotocol/clientCapabilities'] == {}
            if method in ('notifications/initialized', 'notifications/cancelled'):
                self.empty()
            elif method == 'test/echo' or method in ('tools/call', 'resources/read', 'prompts/get'):
                self.reply(body, {'echo': body['params']}, sse='sse' in self.path)
            elif method == 'test/requests':
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()
                for request_id, name in [('server-ping', 'ping'), (0, 'sampling/createMessage')]:
                    pending[(self.path, str(request_id))] = threading.Event()
                    data = {'jsonrpc': '2.0', 'id': request_id, 'method': name, 'params': {}}
                    self.wfile.write(b'data: '+json.dumps(data).encode()+b'\n\n')
                    self.wfile.flush()
                    if not legacy:
                        break
                    assert pending[(self.path, str(request_id))].wait(3)
                if legacy:
                    self.wfile.write(b'data: '+json.dumps({'jsonrpc': '2.0', 'id': body['id'], 'result': {}}).encode()+b'\n\n')
                    self.wfile.flush()
                self.close_connection = True
            elif method in ('test/hold', 'test/disconnect', 'test/wrong-id', 'test/duplicate', 'test/oversized'):
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()
                if method == 'test/wrong-id':
                    self.wfile.write(b'data: '+json.dumps({'jsonrpc': '2.0', 'id': body['id']+1, 'result': {}}).encode()+b'\n\n')
                elif method == 'test/duplicate':
                    raw = b'data: '+json.dumps({'jsonrpc': '2.0', 'id': body['id'], 'result': {}}).encode()+b'\n\n'
                    self.wfile.write(raw+raw)
                elif method == 'test/oversized':
                    self.wfile.write(b'data: '+b'x'*(256*1024))
                else:
                    self.wfile.write(b': waiting\n\n')
                self.wfile.flush()
                if method == 'test/hold':
                    deadline = time.monotonic()+2
                    while time.monotonic() < deadline:
                        readable, _, _ = select.select([self.connection], [], [], .02)
                        if readable and not self.connection.recv(1, socket.MSG_PEEK):
                            with record_lock:
                                disconnected.add(self.path)
                            break
                self.close_connection = True
            elif method == 'test/expired':
                self.empty(404)
            elif method in ('test/bad-type', 'test/duplicate-type', 'test/bad-json', 'test/partial-event'):
                raw = b'{malformed' if method == 'test/bad-json' else json.dumps({'jsonrpc': '2.0', 'id': body['id'], 'result': {}}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain' if method == 'test/bad-type' else 'text/event-stream' if method == 'test/partial-event' else 'application/json')
                if method == 'test/duplicate-type':
                    self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.wfile.write((b'data: ' if method == 'test/partial-event' else b'')+raw)
                self.close_connection = True
            elif method == 'test/redirect':
                self.send_response(302)
                self.send_header('Location', '/trap')
                self.send_header('Content-Length', '0')
                self.end_headers()
            elif method == 'test/error':
                raw = json.dumps({'jsonrpc': '2.0', 'id': body['id'], 'error': {'code': -32602, 'message': 'TOP_SECRET'}}).encode()
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                raise AssertionError(method)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as error:
            failures.append(repr(error))
            self.close_connection = True


class Client:
    def __init__(self, root, url, profile='auto', ca=None, token='owned-test-secret', credential='MCP_FIXTURE_BEARER'):
        root.mkdir()
        env = dict(os.environ, MCP_FIXTURE_BEARER=token)
        env.pop('MCP_FIXTURE_CA_FILE', None)
        if ca:
            env['MCP_FIXTURE_CA_FILE'] = str(ca)
        self.process = subprocess.Popen([binary, '--http', url, str(root), credential, profile], env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.buffer, self.notifications = b'', []
        self.closed = False
        self.opened = self.event('open')

    def event(self, stage):
        deadline = time.monotonic()+8
        while time.monotonic() < deadline:
            while b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                value = json.loads(line)
                if value['stage'] == 'notification':
                    self.notifications.append(value)
                    continue
                assert value['stage'] == stage, (value, stage)
                assert 'TOP_SECRET' not in value.get('error', '')
                return value
            readable, _, _ = select.select([self.process.stdout], [], [], .05)
            if readable:
                raw = os.read(self.process.stdout.fileno(), 65536)
                assert raw, (self.process.poll(), self.process.stderr.read().decode())
                self.buffer += raw
        raise AssertionError(('HTTP driver observation expired', stage, self.process.poll()))

    def send(self, value):
        self.process.stdin.write(json.dumps(value).encode()+b'\n')
        self.process.stdin.flush()

    def call(self, method, **extra):
        self.send({'method': method, **extra})
        return self.event('reply')

    def schema(self, name, schema):
        self.send({'name': name, 'schema': schema})
        return self.event('schema')

    def close(self):
        if self.closed:
            return
        receipt = None
        if self.opened['info'] is not None:
            self.send({'close': True})
            receipt = self.event('close')
        self.process.stdin.close()
        self.process.wait(timeout=6)
        diagnostics = self.process.stderr.read().decode()
        assert self.process.returncode == 0 and 'AddressSanitizer' not in diagnostics and 'runtime error:' not in diagnostics, diagnostics
        self.closed = True
        if receipt is None:
            return None
        assert not receipt['retained'] and not receipt['exited']
        # A rejected constructor has no HTTP handle to retire.
        if self.opened['info'] is not None:
            assert receipt['remote'] and receipt['transport_closed'], receipt
        return receipt


clients = []
servers = []
with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-http-') as directory:
    root = Path(directory)

    def start(tls=False):
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        if tls:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(root/'cert.pem', root/'key.pem')
            server.socket = context.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        servers.append((server, thread))
        return ('https' if tls else 'http')+f'://127.0.0.1:{server.server_port}'

    endpoint = start()

    def client(label, path='modern-json', **options):
        c = Client(root/label, endpoint+'/'+path, **options)
        clients.append(c)
        return c

    def wire(path):
        return [v for v in records if v['path'] == '/'+path]

    try:
        for path, profile, version in [('modern-json', 'auto', '2026-07-28'), ('modern-sse', '2026', '2026-07-28'),
                                       ('legacy-json', 'auto', '2025-11-25'), ('legacy-sse', '2025', '2025-11-25'),
                                       ('legacy-delete405', 'auto', '2025-11-25')]:
            c = client(path, path, profile=profile)
            assert c.opened['status'] == 0 and c.opened['info']['protocol'] == version, c.opened
            value = c.call('test/echo', params={'text': 'café 🙂'}, reenter=True)
            assert value['result']['echo']['text'] == 'café 🙂' and value['phase'] == 2 and value['ready']
            error = c.call('test/error')
            assert error['result'] is None and error['error_code'] == -32602 and error['phase'] == 2 and error['ready']
            if version == '2025-11-25':
                assert c.call('test/requests', reenter=True)['result'] is not None
            assert c.close()['status'] == 0
            requests = wire(path)
            assert sum(v['verb'] == 'DELETE' for v in requests) == (version == '2025-11-25')
            assert all(v['verb'] in ('POST', 'DELETE') for v in requests)

        c = client('headers', 'modern-headers')
        schema = {'type': 'object', 'properties': {
            'tenant': {'type': 'object', 'properties': {'region': {'type': 'string', 'x-mcp-header': 'Tenant'}}},
            'count': {'type': 'integer', 'x-mcp-header': 'Count'}, 'enabled': {'type': 'boolean', 'x-mcp-header': 'Enabled'},
            'empty': {'type': 'string', 'x-mcp-header': 'Empty'}, 'literal': {'type': 'string', 'x-mcp-header': 'Literal'},
            'absent': {'type': 'string', 'x-mcp-header': 'Absent'}}}
        name = 'unicode café tool'
        assert c.schema(name, schema)['status'] == 0
        args = {'tenant': {'region': 'café\r\nX'}, 'count': -9007199254740991, 'enabled': True, 'empty': '', 'literal': '=?base64?literal?=', 'absent': None}
        value = c.call('tools/call', params={'name': name, 'arguments': args})
        assert value['result'] is not None, value
        headers = {k.lower(): v for k, v in wire('modern-headers')[-1]['headers'].items()}

        def decoded(value):
            assert value.startswith('=?base64?') and value.endswith('?=')
            return base64.b64decode(value[9:-2]).decode()

        assert decoded(headers['mcp-name']) == name and decoded(headers['mcp-param-tenant']) == args['tenant']['region']
        assert decoded(headers['mcp-param-literal']) == args['literal']
        assert headers['mcp-param-count'] == '-9007199254740991' and headers['mcp-param-enabled'] == 'true'
        assert headers['mcp-param-empty'] == '' and 'mcp-param-absent' not in headers
        for field, value in [('count', 9007199254740992), ('enabled', 'true')]:
            invalid = dict(args, **{field: value})
            before = len(wire('modern-headers'))
            refused = c.call('tools/call', params={'name': name, 'arguments': invalid})
            assert refused['result'] is None and refused['phase'] == 0 and refused['ready'] and len(wire('modern-headers')) == before
        for method, key, value in [('resources/read', 'uri', 'file:///tmp/café\n'), ('prompts/get', 'name', ' padded prompt ')]:
            assert c.call(method, params={key: value})['result'] is not None
            assert decoded(wire('modern-headers')[-1]['headers']['Mcp-Name']) == value
        invalid_schemas = [
            {'type': 'object', 'x-mcp-header': 'Root'},
            {'type': 'object', 'properties': {'x': {'type': 'number', 'x-mcp-header': 'Number'}}},
            {'type': 'object', 'properties': {'x': {'type': 'string', 'x-mcp-header': 'Bad\r\nHeader'}}},
            {'type': 'object', 'properties': {'x': {'type': 'string', 'x-mcp-header': 'Same'}, 'y': {'type': 'string', 'x-mcp-header': 'same'}}},
            {'type': 'object', 'properties': {'x': {'type': 'array', 'items': {'type': 'string', 'x-mcp-header': 'Item'}}}},
            {'type': 'object', 'oneOf': [{'type': 'string', 'x-mcp-header': 'Union'}]},
            {'type': 'object', '$defs': {'hidden': {'type': 'string', 'x-mcp-header': 'Hidden'}}},
            {'type': 'object', 'properties': {f'p{i}': {'type': 'string', 'x-mcp-header': f'Field{i}'} for i in range(33)}},
        ]
        assert c.schema('other-tool', {'type': 'object'})['status'] == 0
        for invalid in invalid_schemas:
            assert c.schema(name, invalid)['status'] == -1
        before = len(wire('modern-headers'))
        refused = c.call('tools/call', params={'name': name, 'arguments': args})
        assert refused['phase'] == 0 and refused['ready'] and len(wire('modern-headers')) == before
        assert c.call('tools/call', params={'name': 'other-tool', 'arguments': {}})['result'] is not None
        assert c.schema(name, schema)['status'] == 0
        assert c.call('tools/call', params={'name': name, 'arguments': {}})['result'] is not None
        c.close()

        for path in ('modern-error', 'auth-fail'):
            c = client(path, path)
            assert c.opened['status'] == -1 and not c.opened['info']['ready']
            assert not any(v['body'].get('method') == 'initialize' for v in wire(path))
            c.close()
        for method in ('test/wrong-id', 'test/duplicate', 'test/oversized', 'test/disconnect', 'test/redirect', 'test/requests',
                       'test/bad-type', 'test/duplicate-type', 'test/bad-json', 'test/partial-event'):
            path = method.replace('/', '-')
            c = client(path, path)
            reply = c.call(method)
            assert reply['result'] is None and reply['phase'] == 1 and not reply['ready'], (method, reply)
            assert sum(v['body'].get('method') == method for v in wire(path)) == 1
            assert not wire('trap')
            c.close()
        for legacy in (False, True):
            for cancel in (False, True):
                path = ('legacy-' if legacy else 'modern-')+('cancel' if cancel else 'timeout')
                c = client(path, path)
                reply = c.call('test/hold', **({'cancel_after_ms': 50} if cancel else {'timeout_ms': 50}))
                assert reply['result'] is None and reply['phase'] == 1 and not reply['ready']
                requests = wire(path)
                assert sum(v['body'].get('method') == 'test/hold' for v in requests) == 1
                assert sum(v['body'].get('method') == 'notifications/cancelled' for v in requests) == legacy
                deadline = time.monotonic()+3
                while '/'+path not in disconnected and time.monotonic() < deadline:
                    time.sleep(.01)
                assert '/'+path in disconnected, ('Stream still open after cancellation', path)
                c.close()
        c = client('expired', 'legacy-expired')
        reply = c.call('test/expired')
        assert reply['result'] is None and not reply['ready']
        assert sum(v['body'].get('method') == 'initialize' for v in wire('legacy-expired')) == 1
        c.close()
        assert not any(v['verb'] == 'DELETE' for v in wire('legacy-expired'))

        for label, url, options in [('userinfo', endpoint.replace('://', '://user:password@')+'/modern-json', {}),
                                     ('fragment', endpoint+'/modern-json#fragment', {}),
                                     ('remote-http', 'http://example.invalid/mcp', {}),
                                     ('credential', endpoint+'/modern-json', {'token': 'bad\r\nHeader'})]:
            c = Client(root/label, url, **options)
            clients.append(c)
            assert c.opened['status'] == -1
            c.close()
        openssl = shutil.which('openssl')
        assert openssl
        generated = subprocess.run([openssl, 'req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:P-256', '-nodes', '-days', '1',
                                    '-subj', '/CN=owned-mcp-fixture', '-addext', 'subjectAltName=IP:127.0.0.1', '-keyout', str(root/'key.pem'),
                                    '-out', str(root/'cert.pem')], capture_output=True, timeout=10)
        assert generated.returncode == 0, generated.stderr
        secure = start(tls=True)
        for label, url, ca, accepted in [('tls-untrusted', secure+'/tls-untrusted', None, False),
                                          ('tls-trusted', secure+'/tls-trusted', root/'cert.pem', True),
                                          ('tls-hostname', secure.replace('127.0.0.1', 'localhost')+'/tls-hostname', root/'cert.pem', False)]:
            c = Client(root/label, url, ca=ca)
            clients.append(c)
            assert (c.opened['status'] == 0) == accepted, c.opened
            if accepted:
                assert c.call('test/echo')['result'] is not None
            else:
                assert not wire(label)
            c.close()
        assert not failures, failures
    finally:
        cleanup_errors = []
        for c in clients:
            if not c.closed:
                try:
                    c.close()
                except Exception as error:
                    cleanup_errors.append(repr(error))
                    if c.process.poll() is None:
                        c.process.kill()
                    c.process.wait(timeout=5)
        for server, thread in servers:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
        if cleanup_errors and sys.exc_info()[0] is None:
            raise AssertionError(cleanup_errors)
print('MCP HTTP passed: both profiles, JSON/SSE, encoded mirrored headers, legacy sessions/server requests/cancel, TLS, no redirect/replay and local-only retirement; component only.')
