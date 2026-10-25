# SPDX-License-Identifier: MIT
"""Product journal/model/tmux integration with independent live MCP peers."""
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

from mcp_live_fixture import Service
from test_mcp_registry import Case, binary, environment, eventually

variant = sys.argv[2]
tmux = str(Path(sys.argv[3]).resolve()) if variant == 'tmux' else None


def setup(root, transport, protocol, action='echo'):
    case = Case(root, transport, protocol, action=action, service_factory=Service)
    if transport == 'stdio':
        case.profile_value['servers'][0]['argv'][1] = str(Path(__file__).with_name('mcp_live_fixture.py'))
    case.profile_value['servers'][0]['watch_resources'] = ['reference://fixture/à']
    case.save_profile()
    return case


def fire(case):
    observed = case.root/'notification-emitted'
    before = int(observed.read_text()) if observed.exists() else 0
    pending = case.root/'signal.tmp'
    pending.write_text(json.dumps({'event': 'list'}))
    pending.replace(case.root/'event.json')
    eventually(lambda: observed.exists() and int(observed.read_text()) > before)


def wire(case, method):
    return [json.loads(line) for line in (case.root/'wire.jsonl').read_text().splitlines()
            if json.loads(line).get('method') == method]


def events(case, identifier):
    with sqlite3.connect(case.state/'sessions'/identifier/'journal.sqlite') as db:
        return [(kind, json.loads(data)) for kind, data in db.execute('SELECT kind,data FROM events ORDER BY seq')]


with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-live-product-') as directory:
    root = Path(directory)
    if variant == 'cli':
        for transport in ('stdio', 'http'):
            for protocol in ('2025-11-25', '2026-07-28'):
                case = setup(root/(transport+protocol), transport, protocol)
                try:
                    def update(request):
                        if len(case.requests) == 1:
                            case.write_config(mode='normal', revision=2)
                            fire(case)
                    case.context_check = update
                    result = case.run('--prompt', 'Use the current live tool catalog')
                    identifier = case.session(result)
                    rows = case.effects(identifier)
                    records = events(case, identifier)
                    superseded = [data for kind, data in records if kind == 'mcp.response_superseded']
                    assert len(case.requests) == 3 and len(case.calls()) == 1 and len(rows) == 1, (len(case.requests), case.calls(), rows)
                    assert len(superseded) == 1 and superseded[0]['execution_started'] is False, records
                    assert superseded[0]['message']['tool_calls'][0]['id'] == 'mcp_call_1'
                    assert rows[0][1]['call_id'] == 'mcp_call_2' and rows[0][0] == 'completed', rows
                    assert rows[0][1]['registration']['mcp_pipeline'] == superseded[0]['generation']
                    assert superseded[0]['generation'] != superseded[0]['previous_generation']
                    assert any('revision 1' in tool['function']['description'] for tool in case.requests[0]['tools'])
                    assert any('revision 2' in tool['function']['description'] for tool in case.requests[1]['tools'])
                    finished = [data for kind, data in records if kind == 'run.finished'][-1]
                    assert finished['model_requests'] == 3 and finished['exit_code'] == 0
                    assert len(wire(case, 'server/discover' if protocol == '2026-07-28' else 'initialize')) == 1
                    assert not (case.root/'reads.jsonl').exists()
                finally:
                    case.close()
    elif variant == 'native':
        case = setup(root/'native', 'http', '2026-07-28')
        process = None
        gate = root/'native-prefill-release'
        try:
            (case.project/'fixture.txt').write_text('NATIVE-CPU-FIXTURE source for native live catalog qualification.\n')
            env = dict(environment, LIE_AGENT_FIXTURE_PREFILL_GATE=str(gate))
            argv = [binary, 'run', '--jsonl', '--workspace', str(case.project), '--state-dir', str(case.state),
                    '--mcp', str(case.profile), '--backend', 'native', '--model-path', ':fixture:', '--model', 'fixture',
                    '--context', '8192', '--chunk', '2', '--max-tokens', '512', '--prompt', 'AGENT-NATIVE-SCRIPT']
            process = subprocess.Popen(argv, cwd=case.project, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            eventually(lambda: Path(str(gate)+'.entered').exists())
            case.write_config(mode='normal', revision=2)
            fire(case)
            gate.touch()
            output, diagnostics = process.communicate(timeout=12)
            assert process.returncode == 0, (process.returncode, output, diagnostics)
            assert 'AddressSanitizer' not in diagnostics and 'runtime error:' not in diagnostics, diagnostics
            identifier = json.loads(output.splitlines()[0])['session']
            records = events(case, identifier)
            assert len([1 for kind, _ in records if kind == 'mcp.response_superseded']) == 1, records
            rows = case.effects(identifier)
            assert len(rows) == 1 and rows[0][0] == 'completed' and rows[0][1]['name'] == 'read_file', rows
            assert not case.calls() and not case.requests
            assert any(kind == 'run.started' and data['backend'] == 'native-fixture' and not data['native_inference'] for kind, data in records)
            assert [data for kind, data in records if kind == 'run.finished'][-1]['model_requests'] == 3
            assert len(wire(case, 'server/discover')) == 1
        finally:
            gate.touch()
            if process and process.poll() is None:
                process.terminate()
                process.communicate(timeout=8)
            case.close()
    elif variant == 'tmux':
        for transport, protocol in (('stdio', '2025-11-25'), ('http', '2026-07-28')):
            case = setup(root/(transport+protocol), transport, protocol, 'mark')
            def oracle(**config):
                case.write_config(discovery_ttl_ms=0, **config)
            oracle(mode='normal', revision=1)
            clients, identifier = [], None
            tag = hashlib.sha256(str(case.state.resolve()).encode()).hexdigest()[:16]
            managed = Path(f'/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock')
            try:
                created = case.cli('new', '--detach', '--jsonl', '--endpoint',
                                   f'http://127.0.0.1:{case.server.server_port}/v1/chat/completions', '--model', 'fixture',
                                   '--prompt', 'Prepare the original write registration')
                identifier = json.loads(created.stdout)['id']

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

                def send(client, text):
                    while select.select([client[1]], [], [], 0)[0]:
                        os.read(client[1], 65536)
                    os.write(client[1], (text+'\n').encode())

                initial = eventually(lambda: (value := status())['state'] == 'waiting_approval' and value)
                generation = initial['mcp']['generation']
                client = terminal()
                close(client)
                requests, pages = len(case.requests), len(wire(case, 'tools/list'))
                oracle(mode='normal', revision=2)
                fire(case)
                dirty = eventually(lambda: (value := status())['mcp']['peers'][0]['invalidated'] and value)
                assert dirty['clients'] == 0 and not dirty['mcp']['ready'] and dirty['mcp']['generation'] == generation
                assert len(case.requests) == requests and len(wire(case, 'tools/list')) == pages
                assert not case.calls() and not (case.root/'reads.jsonl').exists()
                case.final_only = True
                client = terminal()
                send(client, '/approve write')
                settled = eventually(lambda: (value := status())['state'] == 'idle' and value)
                row = case.effects(identifier)[0]
                assert row[0] == 'completed' and row[2]['error'] == 'tool_registration_changed' and not case.calls(), row
                assert settled['mcp']['generation'] != generation
                assert settled['pid'] == initial['pid'] and settled['nonce'] == initial['nonce']

                case.final_only, case.action, case.arguments = False, 'echo', {'text': 'held live echo'}
                oracle(mode='hold', revision=2)
                send(client, 'Use the refreshed echo registration')
                eventually(lambda: len(case.calls()) == 1)
                close(client)
                generation = status()['mcp']['generation']
                pages = len(wire(case, 'tools/list'))
                oracle(mode='hold', revision=3)
                fire(case)
                held = eventually(lambda: (value := status())['mcp']['peers'][0]['invalidated'] and value)
                assert held['state'] == 'running'
                assert held['mcp']['generation'] == generation and len(wire(case, 'tools/list')) == pages
                (case.root/'release').touch()
                completed = eventually(lambda: (value := status())['state'] == 'idle' and value)
                assert completed['mcp']['generation'] != generation and completed['mcp']['ready']
                assert completed['clients'] == 0 and completed['pid'] == initial['pid'] and completed['nonce'] == initial['nonce']
                assert len(case.calls()) == 1
                rows = case.effects(identifier)
                assert len(rows) == 2 and rows[1][0] == 'completed' and not rows[1][2]['outcome_unknown'], rows

                oracle(mode='bad-list', revision=4)
                fire(case)
                eventually(lambda: status()['mcp']['peers'][0]['invalidated'])
                client = terminal()
                send(client, '/mcp-catalog')
                failed = eventually(lambda: (value := status())['mcp']['alive'] and not value['mcp']['ready'] and
                                    'MCP catalog' in subprocess.run([tmux, '-S', str(managed), 'capture-pane', '-p', '-t', 'lie_'+identifier],
                                    capture_output=True, text=True, timeout=3).stdout and value)
                assert failed['pid'] == initial['pid']
                oracle(mode='normal', revision=4)
                send(client, '/mcp-catalog')
                eventually(lambda: status()['mcp']['ready'])
                close(client)
                assert len(case.calls()) == 1
                assert len(wire(case, 'initialize')) == (1 if protocol == '2025-11-25' else 0)
                if protocol == '2026-07-28':
                    assert len(wire(case, 'subscriptions/listen')) == 1
                    old_generation = status()['mcp']['generation']
                    metadata = len(wire(case, 'server/discover'))
                    requests = len(case.requests)
                    oracle(mode='normal', revision=4, capabilities={'prompts': {}})
                    for _ in range(4):
                        assert status()['clients'] == 0
                    assert len(wire(case, 'server/discover')) == metadata
                    client = terminal()
                    send(client, '/mcp-catalog')
                    changed = eventually(lambda: (value := status())['mcp']['ready'] and
                                         value['mcp']['generation'] != old_generation and value)
                    assert changed['pid'] == initial['pid'] and changed['nonce'] == initial['nonce']
                    assert len(wire(case, 'subscriptions/listen')) == 2
                    case.final_only = True
                    send(client, 'Observe the retired MCP capability')
                    eventually(lambda: len(case.requests) == requests+1 and status()['state'] == 'idle')
                    assert not any(tool['function']['name'].startswith('m_') for tool in case.requests[-1]['tools'])
                    assert len(case.calls()) == 1 and len(case.effects(identifier)) == 2
                    assert not (case.root/'reads.jsonl').exists()
                    close(client)
                case.cli('stop', identifier, profile=False)
            finally:
                (case.root/'release').touch()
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
        raise AssertionError('Unknown live MCP product fixture variant')

print('Live MCP '+variant+': product journal, current registrations, superseded model proposals, same-peer refresh and independent CPU/PTY evidence passed')
