# SPDX-License-Identifier: MIT
"""Observe real C resource-cache decisions at owned stdio/HTTP peers."""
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
URI = 'reference://fixture/à'


class Client:
    def __init__(self, case):
        self.case, self.buffer = case, b''
        self.process = subprocess.Popen([binary, str(case.profile), str(case.project)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, env=environment)
        try:
            self.opened = self.event()
            assert self.opened['status'] == 0, self.opened
        except Exception:
            self.close()
            raise

    def event(self):
        end = time.monotonic()+8
        while time.monotonic() < end:
            if b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                return json.loads(line)
            if select.select([self.process.stdout], [], [], .05)[0]:
                data = os.read(self.process.stdout.fileno(), 65536)
                assert data, (self.process.poll(), self.process.stderr.read().decode())
                self.buffer += data
        raise AssertionError(('Cache fixture observation expired', self.process.poll()))

    def command(self, value):
        self.process.stdin.write(json.dumps(value).encode()+b'\n')
        self.process.stdin.flush()
        return self.event()

    def read(self, uri=URI, server='one', **options):
        return self.command({'selection': {'schema': 1, 'resources': [{'server': server, 'uri': uri}]}, **options})

    def close(self):
        try:
            if self.process.poll() is None:
                value = self.command({'close': True})
                assert value['status'] == 0, value
                self.process.stdin.close()
                self.process.wait(timeout=8)
            diagnostics = self.process.stderr.read().decode()
            assert self.process.returncode == 0, (self.process.returncode, diagnostics)
            assert 'AddressSanitizer' not in diagnostics and 'runtime error:' not in diagnostics, diagnostics
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=8)
            for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
                pipe.close()


def configure(case, **options):
    case.write_config(mode='normal', data=True, revision=1, ttl_ms=60000, **options)
    if case.transport == 'stdio':
        case.profile_value['servers'][0]['argv'][1] = str(Path(__file__).with_name('mcp_live_fixture.py'))
    case.profile_value['servers'][0]['watch_resources'] = [URI]
    case.save_profile()


def wire(case, method='resources/read'):
    return [json.loads(line) for line in (case.root/'wire.jsonl').read_text().splitlines()
            if json.loads(line).get('method') == method]


def item(reply, source=None):
    assert reply['status'] == 0, reply
    result = reply['result']['items'][0]
    if source:
        assert result['observation']['source'] == source, result
    return result


def main():
    with tempfile.TemporaryDirectory(prefix='lie-agent-mcp-cache-') as directory:
        root = Path(directory)
        for transport in ('stdio', 'http'):
            for protocol in ('2025-11-25', '2026-07-28'):
                case = Case(root/(transport+protocol), transport, protocol, auth=transport == 'http', service_factory=Service)
                client = None
                try:
                    configure(case)
                    client = Client(case)
                    first = item(client.read(mutate_result=True, reenter=True), 'peer')
                    assert first['result']['contents'][0]['text'] == 'caller mutation'
                    saved = item(client.read(mutate_result=True), 'owner_cache')
                    assert saved['result']['contents'][0]['text'] == 'caller mutation'
                    cached = item(client.read(), 'owner_cache')
                    assert cached['result_sha256'] == first['result_sha256'] == saved['result_sha256']
                    assert cached['result']['contents'][0]['text'].endswith('revision 1')
                    assert cached['observation']['age_ms'] >= first['observation']['age_ms']
                    assert len(wire(case)) == 1
                    item(client.read('reference://fixture/%C3%A0'), 'peer')
                    assert len(wire(case)) == 2  # No URI normalization aliases.
                    before = len(wire(case))
                    denied = client.read(cancel=True)
                    assert denied['status'] == -1 and denied['result'] is None
                    assert len(wire(case)) == before
                    item(client.read(), 'peer')

                    # prompts/get and tools/call never reuse resource-cache entries.
                    prompt = {'schema': 1, 'prompts': [{'server': 'one', 'name': 'review', 'arguments': {'code': 'selected source'}}]}
                    for _ in range(2):
                        item(client.command({'selection': prompt}), 'peer')
                    assert len(wire(case, 'prompts/get')) == 2
                    alias = next(t['function']['name'] for t in client.opened['tools'] if t['function']['name'].endswith('_echo'))
                    for _ in range(2):
                        call = client.command({'call': alias, 'arguments': {'text': 'same arguments'}})
                        assert call['result']['terminal_result_observed'] and not call['result']['execution_replayed'], call
                    assert len(case.calls()) == 2
                    item(client.read(), 'peer')  # Dispatched tools invalidate reads.

                    # A notification invalidates before TTL, with no background read.
                    previous = len(wire(case))
                    case.write_config(mode='normal', data=True, revision=2, ttl_ms=60000)
                    pending = case.root/'notice.tmp'
                    pending.write_text(json.dumps({'event': 'resource', 'uri': URI}))
                    pending.replace(case.root/'event.json')
                    def dirty():
                        value = client.command({'poll': True})
                        return value if not value['report']['ready'] else None
                    eventually(dirty)
                    assert len(wire(case)) == previous
                    assert client.command({'refresh': False})['status'] == 0
                    assert item(client.read(), 'peer')['result']['contents'][0]['text'].endswith('revision 2')

                    # New owner and authorization epoch never inherit even public data.
                    client.close()
                    client = None
                    if transport == 'http':
                        environment['MCP_PRODUCT_BEARER'] = 'rotated-private-bearer'
                    case.write_config(mode='normal', data=True, revision=3, ttl_ms=60000, read_scope='public')
                    client = Client(case)
                    assert item(client.read(), 'peer')['result']['contents'][0]['text'].endswith('revision 3')
                    item(client.read(), 'owner_cache')

                    # Expiry starts at receipt, never at cache hit, and is not polling.
                    for options in ({'read_ttl_ms': 0}, {'read_ttl_ms': -7}, {'omit_read_ttlMs': True}):
                        case.write_config(mode='normal', data=True, revision=3, ttl_ms=60000, **options)
                        client.command({'call': alias, 'arguments': {'text': 'invalidate'}})
                        count = len(wire(case))
                        item(client.read(), 'peer')
                        item(client.read(), 'peer')
                        assert len(wire(case)) == count+2
                    case.write_config(mode='normal', data=True, revision=3, ttl_ms=60000, read_ttl_ms=300)
                    one = item(client.read(), 'peer')
                    start = time.monotonic()
                    item(client.read(), 'owner_cache')
                    while time.monotonic()-start < .45:
                        time.sleep(.025)
                    count = len(wire(case))
                    client.command({'poll': True})
                    assert len(wire(case)) == count
                    two = item(client.read(), 'peer')
                    assert one['result_sha256'] == two['result_sha256']

                    for options in ({'read_ttl_ms': True}, {'read_ttl_ms': None}, {'read_ttl_ms': 1.5},
                                    {'read_ttl_ms': '100'}, {'read_scope': None}, {'read_scope': 'private\u0000public'},
                                    {'read_scope': 'shared'}, {'data_mode': 'input'}, {'data_mode': 'bad-base64'}):
                        case.write_config(mode='normal', data=True, revision=3, ttl_ms=60000, **options)
                        client.command({'call': alias, 'arguments': {'text': 'invalidate'}})
                        bad = client.read()
                        assert bad['status'] == -1 and bad['result'] is None, bad
                        assert not bad['report']['ready'], bad
                        if options.get('read_scope') == 'private\u0000public':
                            assert not bad['report']['alive'], bad
                            client.close()
                            client = None
                            case.write_config(mode='normal', data=True, revision=3, ttl_ms=60000)
                            client = Client(case)  # Explicit restart after malformed wire JSON.
                            continue
                        refreshed = client.command({'refresh': True})
                        assert refreshed['status'] == 0, (transport, protocol, options, refreshed)

                    case.write_config(mode='normal', data=True, revision=3, ttl_ms=60000,
                                      read_ttl_ms=9223372036854775807, omit_read_cacheScope=True)
                    item(client.read(), 'peer')
                    item(client.read(), 'owner_cache')
                    for i in range(20):
                        item(client.read('reference://fixture/small/'+str(i)), 'peer')
                    count = len(wire(case))
                    item(client.read(), 'peer')  # Old entry evicted at the entry bound.
                    assert len(wire(case)) == count+1
                    case.write_config(mode='normal', data=True, revision=3, ttl_ms=60000, read_bytes=200000)
                    for i in range(8):
                        value = client.read('reference://fixture/large/'+str(i))
                        item(value, 'peer')
                        cache = value['status_view']['resource_cache']
                        assert cache['entries'] <= 16 and cache['encoded_bytes'] <= 1048576, cache
                    count = len(wire(case))
                    item(client.read('reference://fixture/large/0'), 'peer')
                    assert len(wire(case)) == count+1
                    assert not case.requests  # Pure context/cache qualification, no model.
                finally:
                    if client:
                        client.close()
                    case.close()
                    environment['MCP_PRODUCT_BEARER'] = 'fixture-private-bearer'

        first = Case(root/'peer-one', 'http', service_factory=Service)
        second = Case(root/'peer-two', 'http', service_factory=Service)
        client = None
        try:
            configure(first)
            configure(second)
            second.write_config(mode='normal', data=True, revision=2, ttl_ms=60000)
            first.profile_value['servers'].append(second.peer('two'))
            first.save_profile()
            client = Client(first)
            assert item(client.read(), 'peer')['result']['contents'][0]['text'].endswith('revision 1')
            assert item(client.read(server='two'), 'peer')['result']['contents'][0]['text'].endswith('revision 2')
            item(client.read(), 'owner_cache')
            item(client.read(server='two'), 'owner_cache')
            assert len(wire(first)) == len(wire(second)) == 1
        finally:
            if client:
                client.close()
            first.close()
            second.close()

    print('C MCP resource cache passed: exact method/URI/peer and private owner namespace, TTL without polling, notifications/tool invalidation, immutable snapshots, cancellation, invalid hints, bounds and no tool replay; owned CPU peers only.')


if __name__ == '__main__':
    main()
