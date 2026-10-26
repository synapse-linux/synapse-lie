# SPDX-License-Identifier: MIT
"""Real CLI and tmux owners with independent MCP and synthetic inference peers."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from mcp_tool_fixture import Service

binary = str(Path(sys.argv[1]).resolve())
variant = sys.argv[2]
tmux = str(Path(sys.argv[3]).resolve()) if variant == 'tmux' else None
environment = dict(os.environ, TERM='xterm-256color', GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')
for key in ('TMUX', 'TMUX_PANE', 'LIE_AGENT_BACKEND', 'LIE_AGENT_MODEL_PATH'):
    environment.pop(key, None)
if tmux:
    environment['LIE_AGENT_TMUX'] = tmux
environment['MCP_PRODUCT_BEARER'] = 'fixture-private-bearer'


def eventually(function, timeout=8):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        value = function()
        if value:
            return value
        time.sleep(.025)
    raise AssertionError('Owned fixture condition did not complete')


class Case:
    def __init__(self, root, transport='stdio', protocol='2026-07-28', mode='normal', action='echo', auth=False, service_factory=Service):
        self.root = root
        root.mkdir()
        self.project, self.state = root / 'project', root / 'state'
        self.project.mkdir()
        self.protocol, self.transport, self.auth = protocol, transport, auth
        self.action = action
        self.arguments = {'text': 'hello'} if action == 'echo' else {}
        self.requests, self.failures = [], []
        self.final_only, self.context_check = False, None
        self.write_config(mode=mode, revision=1)
        self.service = service_factory(root, protocol)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def respond(self, status, body=b'', mime='application/json', session=False):
                self.send_response(status)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Content-Type', mime)
                if session:
                    self.send_header('Mcp-Session-Id', 'owned-session')
                self.end_headers()
                self.wfile.write(body)

            def do_DELETE(self):
                self.respond(405)

            def do_GET(self):
                if hasattr(outer.service, 'stream'):
                    outer.service.stream(self)
                else:
                    self.respond(405)

            def do_POST(self):
                try:
                    request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    if self.path == '/mcp':
                        if outer.auth:
                            assert self.headers['Authorization'] == 'Bearer '+environment['MCP_PRODUCT_BEARER']
                        if outer.protocol == '2026-07-28':
                            assert self.headers['Mcp-Method'] == request['method']
                            if request['method'] in ('resources/read', 'prompts/get'):
                                name = request['params']['uri' if request['method'] == 'resources/read' else 'name']
                                encoded = name if name.isascii() else '=?base64?'+base64.b64encode(name.encode()).decode()+'?='
                                assert self.headers['Mcp-Name'] == encoded
                            if request['method'] == 'tools/call':
                                assert self.headers['Mcp-Name'] == request['params']['name']
                                if request['params']['name'] == 'echo':
                                    value = request['params']['arguments']['text']
                                    encoded = value if value.isascii() and not value.startswith('=?base64?') else '=?base64?'+base64.b64encode(value.encode()).decode()+'?='
                                    assert self.headers['Mcp-Param-Text'] == encoded
                        response = outer.service.packet(request)
                        fault = getattr(outer.service, 'http_reply_fault', None)
                        rejected = fault(request, response) if fault else None
                        if rejected:
                            status, body, mime = rejected
                            self.respond(status, body, mime)
                            return
                        if response == 'listen':
                            outer.service.stream(self)
                            return
                        if response == 'disconnect':
                            self.close_connection = True
                            self.connection.shutdown(socket.SHUT_RDWR)
                            return
                        if response is None:
                            self.respond(202)
                            return
                        if outer.service.notices:
                            items = [*outer.service.notices, response]
                            outer.service.notices.clear()
                            body = ''.join('data: '+json.dumps(item)+'\n\n' for item in items).encode()
                            self.respond(200, body, 'text/event-stream')
                        else:
                            self.respond(200, json.dumps(response).encode(), session=request['method'] == 'initialize')
                        return
                    assert self.path == '/v1/chat/completions'
                    outer.requests.append(request)
                    if outer.context_check:
                        outer.context_check(request)
                    if outer.final_only or request['messages'][-1]['role'] == 'tool':
                        delta, finish = {'content': 'Observed fixture result.'}, 'stop'
                    else:
                        names = [t['function']['name'] for t in request['tools']]
                        assert not any(n.endswith('_hidden') or n.endswith('_invalid') for n in names), names
                        alias = next(n for n in names if n.startswith('m_') and n.endswith('_'+outer.action))
                        delta = {'tool_calls': [{'index': 0, 'id': 'mcp_call_'+str(len(outer.requests)), 'type': 'function',
                                                  'function': {'name': alias, 'arguments': json.dumps(outer.arguments)}}]}
                        finish = 'tool_calls'
                    frames = [{'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                              {'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]}]
                    self.respond(200, (''.join('data: '+json.dumps(f)+'\n\n' for f in frames)+'data: [DONE]\n\n').encode(), 'text/event-stream')
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                except Exception as error:
                    outer.failures.append(repr(error))
                    self.close_connection = True

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.profile = root / 'mcp.json'
        self.profile_value = {'schema': 1, 'timeout_ms': 4000, 'servers': [self.peer('one')]}
        self.save_profile()

    def peer(self, identifier):
        result = {'id': identifier, 'transport': self.transport, 'protocol': self.protocol,
                  'tools': [{'name': 'echo', 'effect': 'read'}, {'name': 'mark', 'effect': 'write'},
                            {'name': 'command', 'effect': 'command'}, {'name': 'invalid', 'effect': 'read'}]}
        if self.transport == 'stdio':
            result['argv'] = [sys.executable, str(Path(__file__).with_name('mcp_tool_fixture.py')), str(self.root), self.protocol]
        else:
            result['url'] = f'http://127.0.0.1:{self.server.server_port}/mcp'
            if self.auth:
                result['bearer_env'] = 'MCP_PRODUCT_BEARER'
        return result

    def save_profile(self):
        self.profile.write_text(json.dumps(self.profile_value))

    def write_config(self, **value):
        (self.root / 'oracle.json').write_text(json.dumps(value))

    def cli(self, *args, expected=0, profile=True, timeout=15):
        argv = [binary, *args, '--workspace', str(self.project), '--state-dir', str(self.state)]
        if profile:
            argv += ['--mcp', str(self.profile)]
        result = subprocess.run(argv, cwd=self.project, env=environment, capture_output=True, text=True, timeout=timeout)
        assert result.returncode == expected, (args, result.returncode, result.stdout, result.stderr, self.failures)
        assert not self.failures, self.failures
        assert all(s not in result.stderr for s in ('AddressSanitizer', 'runtime error:', 'fixture-private-bearer', 'TOP_SECRET_PEER_ERROR')), result.stderr
        return result

    def run(self, *args, expected=0, profile=True):
        connection = [] if '--model-path' in args else ['--endpoint', f'http://127.0.0.1:{self.server.server_port}/v1/chat/completions']
        return self.cli('run', '--jsonl', *connection,
                        '--model', 'fixture', *args, expected=expected, profile=profile)

    def calls(self):
        path = self.root / 'calls.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def session(self, result):
        return json.loads(result.stdout.splitlines()[0])['session']

    def effects(self, identifier):
        with sqlite3.connect(self.state / 'sessions' / identifier / 'journal.sqlite') as db:
            return [(state, json.loads(intent), json.loads(result) if result else None)
                    for state, intent, result in db.execute('SELECT state,arguments,result FROM effects ORDER BY rowid')]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        assert not self.failures, self.failures


def main():
    with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-product-') as directory:
        root = Path(directory)
        if variant == 'cli':
            for transport in ('stdio', 'http'):
                for protocol in ('2025-11-25', '2026-07-28'):
                    case = Case(root / (transport+protocol), transport, protocol, auth=transport == 'http')
                    try:
                        case.arguments = {'text': 'ciao à'}
                        result = case.run('--prompt', 'Use the configured MCP echo')
                        identifier = case.session(result)
                        row = case.effects(identifier)[0]
                        assert row[0] == 'completed' and row[1]['registration']['origin'] == 'mcp', row
                        assert row[2]['result']['structuredContent']['text'] == 'ciao à'
                        assert row[2]['outcome_unknown'] is False and not row[2]['external_effect_verified']
                        wire = [json.loads(line) for line in (case.root / 'wire.jsonl').read_text().splitlines()]
                        pages = [v['params'].get('cursor') for v in wire if v['method'] == 'tools/list']
                        assert pages == [None, '', 'opaque!last'], pages
                        assert len(case.calls()) == 1 and len(case.requests) == 2
                        assert 'fixture-private-bearer' not in (case.state / 'sessions' / identifier / 'journal.sqlite').read_bytes().decode('latin1')
                    finally:
                        case.close()

            for action, wrong, right in [('mark', '--allow-command', '--allow-write'), ('command', '--allow-write', '--allow-command')]:
                case = Case(root / action, action=action)
                try:
                    identifier = case.session(case.run('--prompt', 'Require the configured policy', wrong, expected=3))
                    assert not case.calls() and case.effects(identifier)[0][0] == 'prepared'
                    case.run('--session', identifier, right, profile=False)
                    assert [v['name'] for v in case.calls()] == [action]
                    assert case.effects(identifier)[0][0] == 'completed'
                finally:
                    case.close()

            case = Case(root / 'changed', action='mark')
            try:
                identifier = case.session(case.run('--prompt', 'Prepare the old descriptor', expected=3))
                case.write_config(mode='normal', revision=2)
                case.run('--session', identifier, '--allow-write', profile=False)
                row = case.effects(identifier)[0]
                assert row[0] == 'completed' and row[2]['error'] == 'tool_registration_changed' and not case.calls(), row
            finally:
                case.close()

            case = Case(root / 'auth-reopen', 'http', action='mark', auth=True)
            try:
                identifier = case.session(case.run('--prompt', 'Bind authorization to this peer incarnation', expected=3))
                case.run('--session', identifier, '--allow-write', profile=False)
                row = case.effects(identifier)[0]
                assert row[2]['error'] == 'tool_registration_changed' and not case.calls(), row
                case.run('--session', identifier, '--prompt', 'Propose a fresh authorized operation', '--allow-write', profile=False)
                assert len(case.calls()) == 1
            finally:
                case.close()

            for transport in ('stdio', 'http'):
                case = Case(root / ('auto-'+transport), transport, '2025-11-25')
                try:
                    case.profile_value['servers'][0]['protocol'] = 'auto'
                    case.save_profile()
                    case.run('--prompt', 'Negotiate the legacy profile')
                    assert len(case.calls()) == 1
                finally:
                    case.close()

            case = Case(root / 'multiple')
            try:
                second = case.peer('two')
                second['tools'] = [{'name': 'echo', 'effect': 'read'}]
                case.profile_value['servers'].append(second)
                case.save_profile()
                case.run('--prompt', 'Disambiguate identical names from two peers')
                names = [t['function']['name'] for t in case.requests[0]['tools']]
                assert len([name for name in names if name.startswith('m_') and name.endswith('_echo')]) == 2
                assert len(case.calls()) == 1
            finally:
                case.close()

            case = Case(root / 'bad-arguments')
            try:
                case.arguments = {'text': 7}
                identifier = case.session(case.run('--prompt', 'Reject arguments before remote dispatch', expected=1))
                assert not case.effects(identifier) and not case.calls()
            finally:
                case.close()

            case = Case(root / 'bad-header', 'http', mode='bad-header', action='mark')
            try:
                result = case.run('--prompt', 'Keep other valid tools when one header binding is invalid', '--allow-write')
                assert len(case.calls()) == 1 and case.calls()[0]['name'] == 'mark'
                assert any(v['type'] == 'mcp.catalog' and any(t['name'] == 'echo' for t in v['data']['rejected'])
                           for v in (json.loads(line) for line in result.stdout.splitlines()))
            finally:
                case.close()

            for mode in ('unknown', 'error', 'input', 'bad-result', 'bad-output'):
                for transport in ('stdio', 'http'):
                    action = 'echo' if mode == 'bad-output' else 'mark'
                    case = Case(root / (mode+transport), transport, mode=mode, action=action)
                    try:
                        result = case.run('--prompt', 'Retain uncertainty', '--allow-write', expected=3)
                        identifier = case.session(result)
                        assert case.effects(identifier)[0][0] == 'outcome_unknown'
                        observed = len(case.requests)
                        case.run('--session', identifier, profile=False, expected=3)
                        assert len(case.requests) == observed and len(case.calls()) == 1, (mode, transport, observed, len(case.requests), case.calls())
                        if action == 'mark':
                            assert (case.root / 'effects.txt').read_text() == 'mark\n'
                    finally:
                        case.close()

            for mode in ('cycle', 'duplicate', 'bad-list'):
                case = Case(root / mode, mode=mode)
                try:
                    case.run('--prompt', 'Reject a broken catalog', expected=1)
                    assert not case.requests and not case.calls()
                finally:
                    case.close()

            for mode in ('data-flag', 'big', 'notify'):
                case = Case(root / mode, mode=mode)
                try:
                    identifier = case.session(case.run('--prompt', 'Keep data separate from effect authority'))
                    row = case.effects(identifier)[0]
                    assert row[0] == 'completed' and len(case.calls()) == 1, row
                    if mode == 'data-flag':
                        assert row[2]['outcome_unknown'] is False and row[2]['result']['outcome_unknown'] is True
                    if mode == 'big':
                        assert 'artifact' in json.dumps(row[2]), row
                    if mode == 'notify':
                        case.write_config(mode='normal', revision=2)
                        case.final_only = True
                        case.run('--session', identifier, profile=False)
                        assert len(case.calls()) == 1
                finally:
                    case.close()
        elif variant == 'tmux':
            case = Case(root / 'persistent', 'http', mode='hold', auth=True)
            clients, identifier = [], None
            tag = hashlib.sha256(str(case.state.resolve()).encode()).hexdigest()[:16]
            managed = Path(f'/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock')
            try:
                result = case.cli('new', '--detach', '--jsonl', '--endpoint', f'http://127.0.0.1:{case.server.server_port}/v1/chat/completions',
                                  '--model', 'fixture', '--prompt', 'Complete only after the terminal closes')
                identifier = json.loads(result.stdout)['id']

                def status():
                    return next(json.loads(line) for line in case.cli('sessions', '--jsonl', profile=False).stdout.splitlines()
                                if json.loads(line)['id'] == identifier)

                def terminal():
                    pid, fd = pty.fork()
                    if not pid:
                        os.chdir(case.project)
                        os.execve(binary, [binary, 'attach', identifier, '--state-dir', str(case.state)], environment)
                    os.set_blocking(fd, False)
                    clients.append([pid, fd])
                    return clients[-1]

                def close(client):
                    os.close(client[1])
                    eventually(lambda: os.waitpid(client[0], os.WNOHANG)[0] == client[0])
                    clients.remove(client)

                eventually(lambda: len(case.calls()) == 1)
                initial = status()
                client = terminal()
                eventually(lambda: status()['clients'] == 1)
                close(client)
                eventually(lambda: status()['clients'] == 0)
                (case.root / 'release').touch()
                settled = eventually(lambda: (value := status())['state'] == 'idle' and value)
                assert settled['pid'] == initial['pid'] and settled['nonce'] == initial['nonce']
                case.write_config(mode='normal', revision=1)
                client = terminal()
                eventually(lambda: status()['clients'] == 1)
                # Drain the terminal, then send a fresh user request to the same owner.
                while select.select([client[1]], [], [], 0)[0]:
                    os.read(client[1], 65536)
                os.write(client[1], b'Second MCP request\n')
                eventually(lambda: len(case.calls()) == 2)
                eventually(lambda: status()['state'] == 'idle')
                assert status()['pid'] == initial['pid'] and len(case.requests) == 4
                close(client)
                # The existing tmux server still has its old environment.
                # Idle attach transfers only the new named credential over IPC.
                environment['MCP_PRODUCT_BEARER'] = 'fixture-rotated-bearer'
                client = terminal()
                eventually(lambda: status()['clients'] == 1)
                while select.select([client[1]], [], [], 0)[0]:
                    os.read(client[1], 65536)
                os.write(client[1], b'Third MCP request after credential refresh\n')
                eventually(lambda: len(case.calls()) == 3)
                eventually(lambda: status()['state'] == 'idle')
                assert status()['pid'] == initial['pid'] and len(case.requests) == 6
                close(client)
                case.cli('stop', identifier, profile=False)
                with sqlite3.connect(case.state / 'sessions' / identifier / 'journal.sqlite') as db:
                    assert db.execute("SELECT count(*) FROM events WHERE kind='mcp.catalog'").fetchone()[0] == 3
                assert len([v for v in (case.root / 'wire.jsonl').read_text().splitlines() if json.loads(v)['method'] == 'server/discover']) == 2
                data = (case.state / 'sessions' / identifier / 'journal.sqlite').read_bytes()
                assert b'fixture-private-bearer' not in data and b'fixture-rotated-bearer' not in data
            finally:
                for pid, fd in clients:
                    os.close(fd)
                    try:
                        os.kill(pid, signal.SIGTERM)
                        os.waitpid(pid, 0)
                    except ProcessLookupError:
                        pass
                if identifier:
                    case.cli('stop', identifier, profile=False)
                if managed.exists():
                    subprocess.run([tmux, '-S', str(managed), 'kill-server'], capture_output=True, timeout=5)
                case.close()
        else:
            raise AssertionError('Unknown MCP registry qualification variant')
    print('Product MCP '+variant+': explicit policy, common registry/journal, bounded catalog and no replay; independent CPU fixtures, not inference/upstream interoperability.')


if __name__ == '__main__':
    main()
