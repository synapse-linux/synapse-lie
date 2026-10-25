# SPDX-License-Identifier: MIT
"""Actual upstream Python 2025 or TypeScript 2026 server transport matrix."""
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time

from test_mcp_registry import Case, binary, environment, eventually

variant = sys.argv[2]
tmux = str(Path(sys.argv[3]).resolve()) if variant == 'tmux' else None
manifest = str(Path(sys.argv[4] if tmux else sys.argv[3]).resolve())
sdk_runtime = str(Path(sys.argv[5] if tmux else sys.argv[4]).resolve())
composition = json.loads(Path(manifest).read_text())
modern = composition.get('implementation') == 'typescript'
sdk_protocol, sdk_version = ('2026-07-28', '2.3.1') if modern else ('2025-11-25', '1.26.0')
fixture = str(Path(__file__).with_name('mcp_node_server.mjs' if modern else 'mcp_upstream_server.py'))
for key in ('NODE_OPTIONS', 'NODE_PATH', 'NODE_COMPILE_CACHE'):
    environment.pop(key, None)
retirements = []


def peer_argv(mode, root):
    return [sdk_runtime, *([] if modern else ['-B']), fixture, manifest, mode, str(root)]


def records(root, name):
    path = root/name
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def events(case, identifier):
    with sqlite3.connect(case.state/'sessions'/identifier/'journal.sqlite') as db:
        return [(kind, json.loads(data)) for kind, data in db.execute('SELECT kind,data FROM events ORDER BY seq')]


class Peer:
    def __init__(self, case, mode):
        self.case, self.mode, self.process = case, mode, None
        self.output = self.diagnostics = None
        try:
            self.start()
        except Exception:
            self.close(expected=None)
            raise

    def start(self):
        case = self.case
        endpoint = case.root/'upstream-endpoint.json'
        endpoint.unlink(missing_ok=True)
        self.output = (case.root/'upstream-stdout.log').open('ab')
        self.diagnostics = (case.root/'upstream-stderr.log').open('ab')
        self.process = subprocess.Popen(peer_argv(self.mode, case.root),
                                        stdout=self.output, stderr=self.diagnostics, env=environment)

        def ready():
            status = self.process.poll()
            assert status is None, (status, (case.root/'upstream-stderr.log').read_text()[-5000:])
            return endpoint.exists()
        eventually(ready, timeout=12)
        value = json.loads(endpoint.read_text())
        assert value['pid'] == self.process.pid
        case.profile_value['servers'][0]['url'] = value['url']
        case.save_profile()

    def close(self, expected=(0, -signal.SIGTERM)):
        if not self.process:
            return
        if self.process.poll() is None:
            self.process.terminate()
        try:
            status = self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=8)
            raise
        finally:
            self.output.close()
            self.diagnostics.close()
        retirements.append({'pid': self.process.pid, 'mode': self.mode, 'exit_code': self.process.returncode})
        self.process = None
        if expected is not None:
            assert status in expected, (status, (self.case.root/'upstream-stderr.log').read_text()[-5000:])


def setup(root, mode, protocol=None, action='echo'):
    protocol = protocol or sdk_protocol
    case = Case(root, 'stdio' if mode == 'stdio' else 'http', protocol, action=action)
    (case.root/'upstream-config.json').write_text('{"revision":1}')
    peer = case.profile_value['servers'][0]
    peer['tools'] = [{'name': 'echo', 'effect': 'read'}, {'name': 'mark', 'effect': 'write'}]
    case.profile_value['timeout_ms'] = 10000
    actor = None
    if mode == 'stdio':
        peer['argv'] = peer_argv(mode, case.root)
    else:
        (case.root/'upstream-bearer').write_text('upstream-private-bearer')
        environment['MCP_UPSTREAM_BEARER'] = 'upstream-private-bearer'
        peer['bearer_env'] = 'MCP_UPSTREAM_BEARER'
        try:
            actor = Peer(case, mode)
        except Exception:
            case.close()
            raise
    case.save_profile()
    return case, actor


with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-upstream-product-') as directory:
    root = Path(directory)
    if variant == 'cli':
        for mode in ('stdio', 'http-json', 'http-sse'):
            for protocol in (sdk_protocol, 'auto'):
                case, peer = setup(root/(mode+protocol), mode, protocol)
                try:
                    selection = case.root/'selection.json'
                    selection.write_text(json.dumps({'schema': 1, 'resources': [{'server': 'one', 'uri': 'upstream://reference'}],
                        'prompts': [{'server': 'one', 'name': 'review', 'arguments': {'code': 'selected source'}}]}))
                    result = case.run('--prompt', 'Read selected upstream data and echo', '--mcp-context', str(selection))
                    identifier = case.session(result)
                    rows = case.effects(identifier)
                    calls = records(case.root, 'upstream-calls.jsonl')
                    assert len(rows) == len(calls) == 1 and rows[0][0] == 'completed', rows
                    assert rows[0][2]['result']['structuredContent']['value'] == 'UPSTREAM:hello'
                    assert not rows[0][2]['outcome_unknown'] and rows[0][1]['registration']['origin'] == 'mcp'
                    data = events(case, identifier)
                    assert any(kind == 'mcp.context.committed' for kind, _ in data)
                    text = '\n'.join(json.dumps(request) for request in case.requests)
                    assert 'UPSTREAM_RESOURCE' in text and 'UPSTREAM_PROMPT' in text
                    assert 'upstream-private-bearer' not in text
                    environment_record = json.loads((case.root/'upstream-environment.json').read_text())
                    assert environment_record['sdk'] == sdk_version and not environment_record['installed']
                    assert environment_record['protocol'] == sdk_protocol
                    if modern:
                        assert not environment_record['cache_modified']
                        assert all(value['era'] == 'modern' for value in calls+records(case.root, 'upstream-control.jsonl'))
                        assert rows[0][2]['result']['resultType'] == 'complete'
                        if mode != 'stdio':
                            exchanges = records(case.root, 'upstream-http.jsonl')
                            assert all(value['revision'] == sdk_protocol and value['status'] == 200 for value in exchanges), exchanges
                            assert {'server/discover', 'tools/list', 'resources/read', 'prompts/get', 'tools/call',
                                    'subscriptions/listen'} <= {value['mcp_method'] for value in exchanges}, exchanges
                            calls_http = [value for value in exchanges if value['mcp_method'] == 'tools/call']
                            assert len(calls_http) == 1
                            mime = 'application/json' if mode == 'http-json' else 'text/event-stream'
                            assert calls_http[0]['content_type'].startswith(mime), calls_http
                    catalog = next(value for kind, value in data if kind == 'mcp.catalog')
                    assert catalog['peers'][0]['subscription']['state'] == 'active'
                    assert len(case.requests) == 2
                    if mode == 'stdio':
                        retirement = [value for kind, value in data if kind == 'mcp.retirement'][-1]
                        assert retirement['exited'] and retirement['exit_code'] in (0, 143) and not retirement['force_sent']
                        if retirement['exit_code'] == 143:
                            assert retirement['term_sent'] and retirement['termination_expected']
                finally:
                    if peer:
                        peer.close()
                    case.close()

            case, peer = setup(root/(mode+'-unknown'), mode, action='mark')
            try:
                (case.root/'upstream-exit-after-effect').touch()
                result = case.run('--prompt', 'Preserve a lost upstream result', '--allow-write', expected=3)
                identifier = case.session(result)
                assert case.effects(identifier)[0][0] == 'outcome_unknown'
                assert (case.root/'upstream-effects.txt').read_text() == 'mark\n'
                before = len(case.requests)
                if peer:
                    assert peer.process.wait(timeout=8) == 23
                    peer.close(expected=(23,))
                    peer.start()
                case.run('--session', identifier, profile=False, expected=3)
                assert len(case.requests) == before and len(records(case.root, 'upstream-calls.jsonl')) == 1
                assert case.effects(identifier)[0][0] == 'outcome_unknown'
            finally:
                if peer:
                    peer.close()
                case.close()
            if modern and mode != 'stdio':
                for denial in (401, 403):
                    case, peer = setup(root/(mode+'-denied-'+str(denial)), mode)
                    try:
                        (case.root/'upstream-config.json').write_text(json.dumps({'revision': 1, 'denial_status': denial}))
                        (case.root/'upstream-bearer').write_text('upstream-denial-credential')
                        case.run('--prompt', 'Refuse unavailable upstream credentials', expected=1)
                        assert not case.requests and not records(case.root, 'upstream-calls.jsonl')
                        assert not records(case.root, 'upstream-control.jsonl')
                        (case.root/'upstream-bearer').write_text('upstream-private-bearer')
                        result = case.run('--prompt', 'Open the explicitly corrected upstream connection')
                        identifier = case.session(result)
                        assert case.effects(identifier)[0][0] == 'completed'
                        assert len(records(case.root, 'upstream-calls.jsonl')) == 1 and len(case.requests) == 2
                        for path in case.state.rglob('*'):
                            if path.is_file():
                                data = path.read_bytes()
                                assert b'upstream-private-bearer' not in data and b'upstream-denial-credential' not in data, path
                    finally:
                        peer.close()
                        case.close()
    elif variant == 'native':
        for mode in ('stdio', 'http-sse'):
            case, peer = setup(root/('native-'+mode), mode)
            try:
                (case.project/'fixture.txt').write_text('NATIVE-CPU-FIXTURE reads alongside actual upstream SDK data.\n')
                selection = case.root/'selection.json'
                selection.write_text(json.dumps({'schema': 1, 'resources': [{'server': 'one', 'uri': 'upstream://reference'}]}))
                result = case.cli('run', '--jsonl', '--backend', 'native', '--model-path', ':fixture:', '--model', 'fixture',
                                  '--context', '8192', '--chunk', '2', '--max-tokens', '512', '--prompt', 'AGENT-NATIVE-SCRIPT',
                                  '--mcp-context', str(selection))
                identifier = case.session(result)
                assert any(kind == 'mcp.context.committed' for kind, _ in events(case, identifier))
                assert len(case.effects(identifier)) == 1 and case.effects(identifier)[0][0] == 'completed'
                assert not records(case.root, 'upstream-calls.jsonl') and not case.requests
                assert any(kind == 'run.started' and value['backend'] == 'native-fixture' and not value['native_inference']
                           for kind, value in events(case, identifier))
            finally:
                if peer:
                    peer.close()
                case.close()
    elif variant == 'tmux':
        for mode in ('stdio', 'http-sse'):
            case, peer = setup(root/('persistent-'+mode), mode)
            clients, identifier = [], None
            tag = hashlib.sha256(str(case.state.resolve()).encode()).hexdigest()[:16]
            managed = Path(f'/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock')
            try:
                result = case.cli('new', '--detach', '--jsonl', '--endpoint',
                                  f'http://127.0.0.1:{case.server.server_port}/v1/chat/completions', '--model', 'fixture',
                                  '--prompt', 'Use an actual upstream SDK server')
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
                    eventually(lambda: status()['clients'] == 1)
                    return clients[-1]

                def close(client):
                    os.close(client[1])
                    eventually(lambda: os.waitpid(client[0], os.WNOHANG)[0] == client[0])
                    clients.remove(client)
                    eventually(lambda: status()['clients'] == 0)

                initial = eventually(lambda: (value := status())['state'] == 'idle' and len(records(case.root, 'upstream-calls.jsonl')) == 1 and value,
                                     timeout=12)
                client = terminal()
                close(client)
                controls = len(records(case.root, 'upstream-control.jsonl'))
                (case.root/'upstream-config.json').write_text('{"revision":2}')
                (case.root/'upstream-notify').touch()
                try:
                    dirty = eventually(lambda: (value := status())['mcp']['peers'][0]['invalidated'] and value)
                except AssertionError:
                    detail = {'mode': mode, 'initial': initial, 'current': status(),
                              'notifications': records(case.root, 'upstream-notifications.jsonl'),
                              'control': records(case.root, 'upstream-control.jsonl'),
                              'calls': records(case.root, 'upstream-calls.jsonl')}
                    path = Path(__file__).resolve().parents[2]/'evidence/agent-release-20261024'/f'mcp-upstream-idle-failure-{mode}-{time.monotonic_ns()}.json'
                    path.write_text(json.dumps(detail, indent=2)+'\n')
                    raise AssertionError(detail)
                assert dirty['clients'] == 0 and dirty['mcp']['generation'] == initial['mcp']['generation']
                assert len(records(case.root, 'upstream-control.jsonl')) == controls and len(case.requests) == 2
                client = terminal()
                while select.select([client[1]], [], [], 0)[0]:
                    os.read(client[1], 65536)
                os.write(client[1], b'Use the current upstream descriptor\n')
                eventually(lambda: len(records(case.root, 'upstream-calls.jsonl')) == 2)
                settled = eventually(lambda: (value := status())['state'] == 'idle' and value)
                calls = records(case.root, 'upstream-calls.jsonl')
                assert calls[0]['pid'] == calls[1]['pid']
                if modern and mode != 'stdio':
                    # MCP 2026 HTTP uses a fresh upstream instance per exchange;
                    # the peer process and the LIE owner remain persistent.
                    assert calls[0]['sdk_session'] != calls[1]['sdk_session']
                else:
                    assert calls[0]['sdk_session'] == calls[1]['sdk_session']
                assert settled['pid'] == initial['pid'] and settled['nonce'] == initial['nonce']
                assert settled['mcp']['generation'] != initial['mcp']['generation'] and len(case.requests) == 4
                close(client)
                if modern:
                    # Keep an actual upstream call in flight after the last
                    # terminal closes, then deliver an SDK subscription event
                    # before the related tool result/progress stream ends.
                    (case.root/'upstream-hold').touch()
                    client = terminal()
                    while select.select([client[1]], [], [], 0)[0]:
                        os.read(client[1], 65536)
                    os.write(client[1], b'Keep the upstream call while detached\n')
                    eventually(lambda: len(records(case.root, 'upstream-calls.jsonl')) == 3)
                    close(client)
                    delivered = len(records(case.root, 'upstream-notifications.jsonl'))
                    (case.root/'upstream-config.json').write_text('{"revision":3}')
                    (case.root/'upstream-notify').touch()
                    eventually(lambda: len(records(case.root, 'upstream-notifications.jsonl')) > delivered)
                    held = eventually(lambda: (value := status())['mcp']['peers'][0]['invalidated'] and value)
                    assert held['clients'] == 0 and held['pid'] == initial['pid'] and held['nonce'] == initial['nonce']
                    assert len(case.requests) == 5
                    (case.root/'upstream-release').touch()
                    finished = eventually(lambda: (value := status())['state'] == 'idle' and len(case.requests) == 6 and value)
                    assert finished['pid'] == initial['pid'] and finished['nonce'] == initial['nonce']
                    assert len(case.effects(identifier)) == 3
                    assert all(row[0] == 'completed' for row in case.effects(identifier))
                case.cli('stop', identifier, profile=False)
            finally:
                (case.root/'upstream-release').touch()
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
                if peer:
                    peer.close()
                case.close()
    else:
        raise AssertionError('Unknown upstream qualification variant')

print(json.dumps({'qualification': 'Actual unmodified upstream MCP SDK transport/protocol, owned domain handlers',
                  'sdk': sdk_version, 'implementation': 'typescript' if modern else 'python',
                  'protocol': sdk_protocol, 'variant': variant, 'retirements': retirements,
                  'modern_2026_qualified': modern, 'dependency_installation': False}))
