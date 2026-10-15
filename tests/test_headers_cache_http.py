#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Real loopback HTTP -> core -> private SSD provenance. Synthetic, NOT-INFERENCE."""
import hashlib
import http.client
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def request(api, path, body=None, headers=()):
    c = http.client.HTTPConnection('127.0.0.1', api, timeout=5)
    try:
        c.putrequest('POST' if body else 'GET', path)
        if body:
            data = json.dumps(body).encode()
            c.putheader('Content-Type', 'application/json')
            c.putheader('Content-Length', str(len(data)))
        for name, value in headers:
            c.putheader(name, value)
        c.endheaders(data if body else None)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def run(binary, root, headers, expected, origin, responses=False):
    api, management = port(), port()
    while api == management:
        management = port()
    store = root / 'store'
    with (root / 'server.log').open('wb') as log:
        p = subprocess.Popen([binary, '--model', ':fixture:', '--context', '8192',
                              '--port', str(api), '--management-port', str(management),
                              '--kv-cache-ram-mb', '0', '--kv-disk-dir', str(store),
                              '--kv-disk-space-mb', '1', '--kv-disk-staging-mb', '1',
                              '--kv-cache-min-tokens', '1', '--kv-cache-cold-max-tokens', '8192',
                              '--kv-cache-boundary-trim-tokens', '0', '--kv-cache-boundary-align-tokens', '0',
                              '--kv-cache-capture-finish', 'off', '--kv-cache-priority', 'multiagent'],
                             stdout=log, stderr=log)
        try:
            until = time.monotonic() + 5
            while True:
                assert p.poll() is None, (root / 'server.log').read_text()
                try:
                    if request(management, '/actuator/health/readiness')[0] == 200:
                        break
                except OSError:
                    pass
                assert time.monotonic() < until
                time.sleep(.01)
            with socket.create_connection(('127.0.0.1', api), timeout=5) as client:
                client.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Session-Affinity: ' + b'a' * 17000 + b'\r\nContent-Length: 2\r\n\r\n{}')
                assert client.recv(1024).startswith(b'HTTP/1.1 431')
            body = {'model': 'cpu-test-fixture'}
            if responses:
                body.update(input='header context test', max_output_tokens=1, store=True)
            else:
                body.update(messages=[{'role': 'user', 'content': 'header context test'}], max_tokens=1)
            status, wire = request(api, '/v1/responses' if responses else '/v1/chat/completions', body, headers)
            assert status == 200, (status, wire, (root / 'server.log').read_text())
            result = json.loads(wire)
            assert result['usage']['input_tokens' if responses else 'prompt_tokens'] > 0
        finally:
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        assert p.returncode == 0, (p.returncode, (root / 'server.log').read_text())
    files = list(store.glob('*.lie'))
    assert files, list(store.iterdir())
    for file in files:
        data = file.read_bytes()
        assert data[:8] == b'LIEPFX1\0'
        sections, = struct.unpack_from('<I', data, 20)
        codec, = struct.unpack_from('<I', data, 36)
        payload, = struct.unpack_from('<Q', data, 152 if codec else 40)
        at = 160 + 64 * sections + payload
        assert data[at:at+8] == b'LIECACH2'
        retention, extra = struct.unpack_from('<II', data, at+48)
        assert retention == origin, retention
        if expected:
            assert extra == 44 and data[at+64:at+68] == b'KSI\x01'
            assert data[at+68:at+108].decode() == hashlib.sha1(expected.encode()).hexdigest()
        else:
            assert extra == 0


def main(binary):
    cases = [([('X-Session-Affinity', 'private-session-A'), ('X-DS4-Message-Origin', 'subagent')], 'private-session-A', 1, False),
             ([('X-DS4-Session-ID', 'private-session-B'), ('X-Session-Affinity', 'private-session-B')], 'private-session-B', 2, True),
             ([('X-Session-Affinity', 'private-session-C'), ('X-Session-Affinity', 'private-session-C')], None, 2, False)]
    with tempfile.TemporaryDirectory(prefix='lie-http-session-') as directory:
        for i, (headers, expected, origin, responses) in enumerate(cases):
            root = Path(directory) / str(i)
            root.mkdir()
            run(binary, root, headers, expected, origin, responses)
    print('HTTP Chat/Responses -> core -> SSD session provenance: PASS (NOT-INFERENCE)')


if __name__ == '__main__':
    main(sys.argv[1])
