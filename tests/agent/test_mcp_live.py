# SPDX-License-Identifier: MIT
"""Live C registry snapshots/freshness; raw calls here are not product grants."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

from mcp_live_fixture import Service
from test_mcp_registry import Case, environment, eventually

binary = str(Path(sys.argv[1]).resolve())


def configure(case, **config):
    case.write_config(mode='normal', revision=1, **config)
    if case.transport == 'stdio':
        case.profile_value['servers'][0]['argv'][1] = str(Path(__file__).with_name('mcp_live_fixture.py'))
    case.profile_value['servers'][0]['watch_resources'] = ['reference://fixture/à']
    case.save_profile()


def fire(case, event='list'):
    pending = case.root/'signal.tmp'
    pending.write_text(json.dumps({'event': event, 'uri': 'reference://fixture/à'}))
    pending.replace(case.root/'event.json')


def wire(case, method):
    return [json.loads(line) for line in (case.root/'wire.jsonl').read_text().splitlines()
            if json.loads(line).get('method') == method]


class Client:
    def __init__(self, case):
        self.process = subprocess.Popen([binary, str(case.profile), str(case.project)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment)
        self.buffer, self.closed, self.notices = b'', False, 0
        try:
            self.opened = self.event()
            assert self.opened['stage'] == 'open' and self.opened['status'] == 0, self.opened
        except Exception:
            self.close()
            raise

    def event(self):
        end = time.monotonic()+8
        while time.monotonic() < end:
            if b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                value = json.loads(line)
                assert 'TOP_SECRET' not in json.dumps(value), value
                self.notices = sum(peer['notifications'] for peer in value['report'].get('peers', []))
                return value
            if select.select([self.process.stdout], [], [], .05)[0]:
                data = os.read(self.process.stdout.fileno(), 65536)
                assert data, (self.process.poll(), self.process.stderr.read().decode())
                self.buffer += data
        raise AssertionError(('Live registry observation expired', self.buffer, self.process.poll()))

    def send(self, value):
        self.process.stdin.write(json.dumps(value).encode()+b'\n')
        self.process.stdin.flush()

    def command(self, value):
        self.send(value)
        return self.event()

    def invalidated(self):
        previous = self.notices
        def check():
            value = self.command({'poll': True})
            return value if self.notices > previous and any(peer['invalidated'] for peer in value['report']['peers']) else None
        return eventually(check)

    def close(self):
        if self.closed:
            return
        try:
            result = self.command({'close': True})
            assert result['stage'] == 'close' and result['status'] == 0, result
            self.process.stdin.close()
            self.process.wait(timeout=8)
            diagnostics = self.process.stderr.read().decode()
            assert self.process.returncode == 0, (self.process.returncode, diagnostics)
            assert 'AddressSanitizer' not in diagnostics and 'runtime error:' not in diagnostics, diagnostics
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=8)
            if not self.process.stdin.closed:
                self.process.stdin.close()
            self.process.stdout.close()
            self.process.stderr.close()
            self.closed = True


with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-live-') as directory:
    root = Path(directory)
    for transport in ('stdio', 'http'):
        for protocol in ('2025-11-25', '2026-07-28'):
            case = Case(root/(transport+protocol), transport, protocol, service_factory=Service)
            client = None
            try:
                configure(case, ttl_ms=60000)
                client = Client(case)
                initial = client.opened
                generation = initial['report']['generation']
                alias = next(t['function']['name'] for t in initial['tools'] if t['function']['name'].endswith('_echo'))
                assert initial['report']['peers'][0]['subscription']['state'] == 'active', initial
                pages = len(wire(case, 'tools/list'))
                assert pages == 3
                fresh = client.command({'refresh': True})
                assert fresh['status'] == 0 and fresh['report']['generation'] == generation
                assert len(wire(case, 'tools/list')) == pages
                case.write_config(mode='normal', revision=2, ttl_ms=60000)
                fire(case, 'resource')
                dirty = client.invalidated()
                assert not dirty['report']['ready'] and dirty['report']['alive'] and dirty['report']['generation'] == generation, dirty
                assert len(wire(case, 'tools/list')) == pages
                denied = client.command({'call': alias, 'arguments': {'text': 'unready'}})
                assert not denied['result']['dispatch_sent'] and not denied['result']['outcome_unknown'] and not case.calls(), denied
                updated = client.command({'refresh': False})
                assert updated['status'] == 0 and updated['report']['ready'] and updated['report']['generation'] != generation, updated
                assert updated['data']['servers'][0]['resources'][0]['name'] == 'Reference 2'
                assert updated['data']['servers'][0]['prompts'][0]['description'] == 'Prompt revision 2'
                generation = updated['report']['generation']

                case.write_config(mode='hold', revision=2, ttl_ms=60000)
                client.send({'call': alias, 'arguments': {'text': 'held'}, 'reenter': True})
                eventually(lambda: len(case.calls()) == 1)
                before = len(wire(case, 'tools/list'))
                case.write_config(mode='hold', revision=3, ttl_ms=60000)
                fire(case)
                eventually(lambda: not (case.root/'event.json').exists())
                assert len(wire(case, 'tools/list')) == before
                (case.root/'release').touch()
                held = client.event()
                assert held['result']['terminal_result_observed'] and not held['result']['outcome_unknown'], held
                assert held['report']['generation'] == generation and not held['report']['ready'], held
                assert len(wire(case, 'tools/list')) == before and len(case.calls()) == 1
                changed = client.command({'refresh': False})
                assert changed['status'] == 0 and changed['report']['generation'] != generation, changed
                generation = changed['report']['generation']

                for config in ({'ttl_ms': 'bad'}, {'mixed_scope': True}, {'change_during_list': True}):
                    case.write_config(mode='normal', revision=4, **config)
                    fire(case)
                    client.invalidated()
                    failed = client.command({'refresh': False})
                    assert failed['status'] == -1 and not failed['report']['ready'] and failed['report']['alive'], (config, failed)
                    assert failed['report']['generation'] == generation and 'data' not in failed, failed
                case.write_config(mode='normal', revision=4, ttl_ms=60000)
                recovered = client.command({'refresh': False})
                assert recovered['status'] == 0 and recovered['report']['ready'] and recovered['report']['generation'] != generation, recovered
                case.write_config(mode='normal', revision=5, remove_echo=True)
                fire(case)
                client.invalidated()
                removed = client.command({'refresh': False})
                assert removed['status'] == 0 and not any(t['function']['name'] == alias for t in removed['tools']), removed
                assert len(case.calls()) == 1
                assert len(wire(case, 'server/discover' if protocol == '2026-07-28' else 'initialize')) == 1
                if protocol == '2026-07-28':
                    assert len(wire(case, 'subscriptions/listen')) == 1
                client.close()
            finally:
                (case.root/'release').touch()
                if client:
                    client.close()
                case.close()

            case = Case(root/(transport+protocol+'-ttl'), transport, protocol, service_factory=Service)
            client = None
            try:
                configure(case, ttl_ms=60000, page_ttl_ms=80)
                client = Client(case)
                before = len(wire(case, 'tools/list'))
                generation = client.opened['report']['generation']
                eventually(lambda: not client.command({'poll': True})['report']['peers'][0]['catalog_fresh'])
                assert len(wire(case, 'tools/list')) == before
                case.write_config(mode='normal', revision=2, ttl_ms=60000)
                refreshed = client.command({'refresh': True})
                assert refreshed['status'] == 0 and refreshed['report']['generation'] != generation, refreshed
                assert len(wire(case, 'tools/list')) == before+3
                case.write_config(mode='normal', revision=3, ttl_ms=-1)
                fire(case)
                client.invalidated()
                stale = client.command({'refresh': False})
                assert stale['status'] == 0 and not stale['report']['peers'][0]['catalog_fresh'], stale
                before = len(wire(case, 'tools/list'))
                assert client.command({'refresh': True})['status'] == 0
                assert len(wire(case, 'tools/list')) == before+3
                client.close()
            finally:
                if client:
                    client.close()
                case.close()

    first = Case(root/'atomic-first', 'http', service_factory=Service)
    second = Case(root/'atomic-second', 'http', service_factory=Service)
    client = None
    try:
        configure(first)
        configure(second)
        other = json.loads(json.dumps(second.profile_value['servers'][0]))
        other['id'] = 'two'
        first.profile_value['servers'].append(other)
        first.save_profile()
        client = Client(first)
        generation = client.opened['report']['generation']
        first.write_config(mode='normal', revision=2)
        second.write_config(mode='bad-list', revision=2)
        fire(first)
        client.invalidated()
        failed = client.command({'refresh': False})
        assert failed['status'] == -1 and failed['report']['generation'] == generation and not failed['report']['ready'] and 'data' not in failed, failed
        second.write_config(mode='normal', revision=2)
        success = client.command({'refresh': False})
        assert success['status'] == 0 and success['report']['generation'] != generation, success
        assert all(peer['resources'][0]['name'] == 'Reference 2' for peer in success['data']['servers'])
        assert len(wire(first, 'server/discover')) == len(wire(second, 'server/discover')) == 1
        client.close()
    finally:
        if client:
            client.close()
        first.close()
        second.close()

    case = Case(root/'bounded-status', 'http', service_factory=Service)
    client = None
    try:
        configure(case)
        base = case.profile_value['servers'][0]
        base['watch_resources'] = ['reference://watch-uri-'+str(index)+'/'+'x'*120 for index in range(32)]
        case.profile_value['servers'] = [dict(base, id='s'+str(index)+'a'*62) for index in range(8)]
        case.save_profile()
        assert case.profile.stat().st_size < 65536
        client = Client(case)
        result = client.opened
        compact = json.dumps(result['status_view'], separators=(',', ':'))
        assert len(compact) < 2500 and len(result['status_view']['peers']) == 8
        assert 'watch-uri-' not in compact and len(json.dumps(result['report'])) > 32768
        client.close()
    finally:
        if client:
            client.close()
        case.close()

print('Live C MCP registry: both eras/transports, idle/held-call invalidation, atomic multi-peer snapshots, bounded IPC status, stale preflight, TTL/page scope, no background reads/restart/replay and explicit failure recovery passed')
