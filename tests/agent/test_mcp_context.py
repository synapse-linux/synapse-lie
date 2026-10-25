# SPDX-License-Identifier: MIT
"""Owned product MCP resources/prompts and atomic, explicitly selected context."""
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
from test_mcp_registry import Case, binary, environment, eventually

variant = sys.argv[2]
tmux = str(Path(sys.argv[3]).resolve()) if variant == 'tmux' else None
if tmux:
    environment['LIE_AGENT_TMUX'] = tmux


def setup(root, transport='stdio', protocol='2026-07-28', data_mode='normal'):
    case = Case(root, transport, protocol)
    case.write_config(data=True, data_mode=data_mode, revision=1)
    case.profile_value['servers'][0]['tools'] = []
    case.save_profile()
    case.final_only = True
    selection = {'schema': 1, 'resources': [{'server': 'one', 'uri': 'reference://fixture/à'}],
                 'prompts': [{'server': 'one', 'name': 'review', 'arguments': {'code': 'selected source'}}]}
    path = root / 'selection.json'
    path.write_text(json.dumps(selection))
    return case, path, selection


def journal(case, identifier):
    with sqlite3.connect(case.state / 'sessions' / identifier / 'journal.sqlite') as db:
        return [(seq, kind, json.loads(data)) for seq, kind, data in db.execute('SELECT seq,kind,data FROM events ORDER BY seq')]


def check_request(request):
    messages = request['messages']
    references = [m for m in messages if isinstance(m.get('content'), str) and m['content'].startswith('Explicitly selected MCP reference data')]
    assert len(references) == 1 and references[0]['role'] == 'user', messages
    bundle = json.loads(references[0]['content'].split('\n', 1)[1])
    assert len(bundle['items']) == 2
    assert all(len(v['result_sha256']) == 64 for v in bundle['items'])
    assert 'SOURCE_MARKER' in references[0]['content'] and 'PROMPT_MARKER' in references[0]['content']
    assert not any(m['role'] == 'assistant' for m in messages), messages


with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-context-') as directory:
    root = Path(directory)
    if variant == 'cli':
        for transport in ('stdio', 'http'):
            for protocol in ('2025-11-25', '2026-07-28'):
                case, path, selection = setup(root / (transport+protocol), transport, protocol)
                try:
                    catalog = json.loads(case.cli('mcp-catalog', '--jsonl').stdout)
                    server = catalog['servers'][0]
                    assert server['resources'][0]['uri'] == 'reference://fixture/à'
                    assert server['resourceTemplates'][0]['uriTemplate'].endswith('{path}')
                    assert server['prompts'][0]['arguments'][0]['required'] is True
                    assert not (case.root / 'reads.jsonl').exists() and not case.requests
                    case.context_check = check_request
                    result = case.run('--prompt', 'Use only the explicitly selected reference', '--mcp-context', str(path))
                    identifier = case.session(result)
                    events = journal(case, identifier)
                    assert sum(kind == 'mcp.context.committed' for _, kind, _ in events) == 1
                    before = (case.root / 'reads.jsonl').read_text()
                    case.context_check = None
                    case.run('--session', identifier, profile=False)
                    assert (case.root / 'reads.jsonl').read_text() == before
                    assert sum(kind == 'mcp.context.committed' for _, kind, _ in journal(case, identifier)) == 1
                finally:
                    case.close()

        for mode in ('bad-role', 'bad-base64', 'both-payloads', 'disconnect', 'input'):
            case, path, selection = setup(root / mode, 'http', data_mode=mode)
            try:
                result = case.run('--prompt', 'No partial context on failure', '--mcp-context', str(path), expected=1)
                identifier = case.session(result)
                events = journal(case, identifier)
                assert not case.requests and not any(kind == 'message' for _, kind, _ in events)
                assert any(kind == 'mcp.context.failed' for _, kind, _ in events)
                assert not any(kind == 'mcp.context.committed' for _, kind, _ in events)
            finally:
                case.close()

        for kind in ('missing-required', 'wrong-type', 'unknown-argument', 'unknown-peer', 'unknown-prompt'):
            case, path, selection = setup(root / kind)
            try:
                prompt = selection['prompts'][0]
                if kind == 'missing-required':
                    prompt['arguments'] = {}
                elif kind == 'wrong-type':
                    prompt['arguments']['code'] = 7
                elif kind == 'unknown-argument':
                    prompt['arguments']['other'] = 'unexpected'
                elif kind == 'unknown-peer':
                    prompt['server'] = 'absent'
                else:
                    prompt['name'] = 'absent'
                path.write_text(json.dumps(selection))
                case.run('--prompt', 'Preflight every selected item before any read', '--mcp-context', str(path), expected=1)
                assert not (case.root / 'reads.jsonl').exists() and not case.requests
            finally:
                case.close()

        for mode in ('catalog-cycle', 'duplicate-arguments', 'no-templates', 'blob', 'large'):
            case, path, selection = setup(root / mode, data_mode=mode)
            try:
                if mode in ('catalog-cycle', 'duplicate-arguments'):
                    case.cli('mcp-catalog', '--jsonl', expected=1)
                    assert not case.requests
                elif mode == 'no-templates':
                    catalog = json.loads(case.cli('mcp-catalog', '--jsonl').stdout)
                    assert catalog['servers'][0]['resourceTemplates'] == []
                elif mode == 'large':
                    case.run('--prompt', 'Refuse a request above the estimated budget', '--mcp-context', str(path), '--context', '512', '--max-tokens', '128', expected=3)
                    assert not case.requests
                else:
                    case.run('--prompt', 'Preserve selected binary as labelled data', '--mcp-context', str(path))
                    message = next(m for m in case.requests[0]['messages'] if m['content'].startswith('Explicitly selected MCP reference data'))
                    bundle = json.loads(message['content'].split('\n', 1)[1])
                    assert bundle['items'][0]['result']['contents'][0]['blob'] == 'AAEC/w=='
            finally:
                case.close()

        case, path, selection = setup(root / 'rollback')
        try:
            first = case.run('--prompt', 'Create a session')
            identifier = case.session(first)
            dbpath = case.state / 'sessions' / identifier / 'journal.sqlite'
            with sqlite3.connect(dbpath) as db:
                db.execute("CREATE TRIGGER reject_mcp_context BEFORE INSERT ON events WHEN NEW.kind='mcp.context.committed' BEGIN SELECT RAISE(ABORT,'owned context rollback fixture'); END")
            before = len([1 for _, kind, _ in journal(case, identifier) if kind == 'message'])
            case.run('--session', identifier, '--prompt', 'Rollback all context data', '--mcp-context', str(path), expected=1)
            assert len([1 for _, kind, _ in journal(case, identifier) if kind == 'message']) == before
            assert len(case.requests) == 1
        finally:
            case.close()

        case, path, selection = setup(root / 'cancel', 'http', data_mode='hold')
        process = None
        try:
            argv = [binary, 'run', '--jsonl', '--workspace', str(case.project), '--state-dir', str(case.state),
                    '--mcp', str(case.profile), '--mcp-context', str(path), '--prompt', 'Cancel selected context',
                    '--endpoint', f'http://127.0.0.1:{case.server.server_port}/v1/chat/completions', '--model', 'fixture']
            process = subprocess.Popen(argv, cwd=case.project, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            eventually(lambda: (case.root / 'reads.jsonl').exists())
            process.send_signal(signal.SIGINT)
            out, error = process.communicate(timeout=8)
            assert process.returncode == 130, (process.returncode, out, error)
            identifier = json.loads(out.splitlines()[0])['session']
            assert not case.requests
            assert any(kind == 'mcp.context.failed' for _, kind, _ in journal(case, identifier))
            assert len((case.root / 'reads.jsonl').read_text().splitlines()) == 1
        finally:
            if process and process.poll() is None:
                process.terminate()
                process.communicate(timeout=8)
            (case.root / 'release').touch()
            case.close()
    elif variant == 'native':
        case, path, selection = setup(root / 'native')
        try:
            (case.project / 'fixture.txt').write_text('NATIVE-CPU-FIXTURE source.\n')
            result = case.cli('run', '--jsonl', '--backend', 'native', '--model-path', ':fixture:', '--model', 'fixture',
                              '--context', '8192', '--chunk', '2', '--max-tokens', '512', '--prompt', 'AGENT-NATIVE-SCRIPT', '--mcp-context', str(path))
            identifier = case.session(result)
            assert any(kind == 'mcp.context.committed' for _, kind, _ in journal(case, identifier))
            assert case.effects(identifier)[0][0] == 'completed'
            assert not case.requests
        finally:
            case.close()
    elif variant == 'tmux':
        case, path, selection = setup(root / 'persistent', 'http', data_mode='hold')
        clients, identifier = [], None
        tag = hashlib.sha256(str(case.state.resolve()).encode()).hexdigest()[:16]
        managed = Path(f'/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock')
        try:
            case.context_check = check_request
            result = case.cli('new', '--detach', '--jsonl', '--endpoint', f'http://127.0.0.1:{case.server.server_port}/v1/chat/completions',
                              '--model', 'fixture', '--prompt', 'Use selected context after terminal close', '--mcp-context', str(path))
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

            eventually(lambda: (case.root / 'reads.jsonl').exists())
            initial = status()
            client = terminal()
            eventually(lambda: status()['clients'] == 1)
            close(client)
            (case.root / 'release').touch()
            eventually(lambda: status()['state'] == 'idle' and len(case.requests) == 1)
            assert status()['pid'] == initial['pid'] and status()['nonce'] == initial['nonce']
            case.context_check = None
            case.write_config(data=True, data_mode='normal', revision=1)
            client = terminal()
            eventually(lambda: status()['clients'] == 1)
            while select.select([client[1]], [], [], 0)[0]:
                os.read(client[1], 65536)
            os.write(client[1], ('/mcp-context '+str(path)+'\n').encode())
            eventually(lambda: sum(kind == 'mcp.context.committed' for _, kind, _ in journal(case, identifier)) == 2)
            assert len(case.requests) == 1
            references = [json.loads(data['content'].split('\n', 1)[1]) for _, kind, data in journal(case, identifier)
                          if kind == 'message' and isinstance(data.get('content'), str)
                          and data['content'].startswith('Explicitly selected MCP reference data')]
            assert references[0]['items'][0]['observation']['source'] == 'peer'
            assert references[1]['items'][0]['observation']['source'] == 'owner_cache'
            assert references[1]['items'][0]['result_sha256'] == references[0]['items'][0]['result_sha256']
            reads = [json.loads(line)['method'] for line in (case.root/'reads.jsonl').read_text().splitlines()]
            assert reads.count('resources/read') == 1 and reads.count('prompts/get') == 2, reads
            close(client)
            case.cli('stop', identifier, profile=False)
            before = (case.root / 'reads.jsonl').read_text()
            case.cli('resume', identifier, '--detach', '--jsonl', profile=False)
            assert (case.root / 'reads.jsonl').read_text() == before
            case.cli('stop', identifier, profile=False)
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
        raise AssertionError('Unknown MCP context qualification variant')
print('MCP context '+variant+': explicit resource/prompt selection, provenance, atomic message and bounded role/data validation; independent CPU oracles only.')
