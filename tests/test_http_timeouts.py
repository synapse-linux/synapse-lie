#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Real HTTP receipt/deadline tests; synthetic CPU executor, no model or GPU."""
import contextlib
import http.client
import json
from pathlib import Path
import select
import socket
import subprocess
import sys
import tempfile
import time

BINARY = sys.argv[1]


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def get(p, path):
    c = http.client.HTTPConnection('127.0.0.1', p, timeout=3)
    try:
        c.request('GET', path)
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()


def connect(p):
    return socket.create_connection(('127.0.0.1', p), timeout=4)


def receive(s):
    r = http.client.HTTPResponse(s)
    r.begin()
    try:
        return r.status, r.reason, json.loads(r.read())
    finally:
        r.close()


def request_header(length, method=b'GET', path=b'/v1/models'):
    return (method + b' ' + path + b' HTTP/1.1\r\nHost: localhost\r\n'
            b'Connection: close\r\nContent-Length: ' + str(length).encode() + b'\r\n\r\n')


def payload(text='normal'):
    return json.dumps({'model': 'cpu-test-fixture', 'messages': [
        {'role': 'user', 'content': text}], 'max_tokens': 8, 'temperature': 0}).encode()


@contextlib.contextmanager
def serving(timeout_ms):
    api, management = port(), port()
    while api == management:
        management = port()
    with tempfile.TemporaryDirectory(prefix='lie-timeout-NOT-INFERENCE-') as directory:
        log_path = Path(directory) / 'server.log'
        with log_path.open('wb') as log:
            child = subprocess.Popen([
                BINARY, '--host', '127.0.0.1', '--port', str(api),
                '--management-host', '127.0.0.1', '--management-port', str(management),
                '--model', ':fixture:', '--kv-cache-ram-mb', '0',
                '--request-timeout-ms', str(timeout_ms)], stdout=log, stderr=log)
            try:
                until = time.monotonic() + 5
                while True:
                    assert child.poll() is None, log_path.read_text()
                    try:
                        if get(management, '/actuator/health/readiness')[0] == 200:
                            break
                    except OSError:
                        pass
                    assert time.monotonic() < until, log_path.read_text()
                    time.sleep(.02)
                yield api, management, log_path
            except BaseException:
                print(log_path.read_text(), file=sys.stderr)
                raise
            finally:
                if child.poll() is None:
                    child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=3)
                    raise
            output = log_path.read_text()
            assert child.returncode == 0, output
            assert 'AddressSanitizer' not in output and 'runtime error:' not in output, output


def progressing_receipt():
    with serving(12000) as (api, management, log):
        before = get(management, '/actuator/llm')[1]['scheduler']['completed']
        with contextlib.ExitStack() as stack:
            header, body, chunked, chat = [stack.enter_context(connect(api)) for _ in range(4)]
            header.sendall(b'GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Test: ')
            body.sendall(request_header(13))
            chunked.sendall(b'GET /v1/models HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n')
            data = payload() + b' ' * (269 * 1024)
            chat.sendall(request_header(len(data), b'POST', b'/v1/chat/completions'))
            started = time.monotonic()
            for i in range(13):
                time.sleep(max(0, started + .5 * i - time.monotonic()))
                header.sendall(b'x')
                body.sendall(b'x')
                chunked.sendall(b'1\r\nx\r\n')
                chat.sendall(data[len(data) * i // 13:len(data) * (i + 1) // 13])
                if i < 12:
                    assert not select.select([header, body, chunked, chat], [], [], 0)[0], 'Receipt closed/responded before completion'
                if i == 7:
                    assert get(management, '/actuator/health/liveness')[0] == 200
                    assert get(management, '/actuator/llm')[1]['scheduler']['completed'] == before
            header.sendall(b'\r\n\r\n')
            chunked.sendall(b'0\r\n\r\n')
            replies = [receive(s) for s in (header, body, chunked, chat)]
            assert all(r[0] == 200 for r in replies), replies
            assert replies[3][2]['usage']['completion_tokens'] == 8
            assert time.monotonic() - started > 5
        assert '"event":"http_timeout"' not in log.read_text()
        print('Slow headers, Content-Length, chunked body and 269 KiB Chat receipt exceed 5s: PASS')


def configured_bounds():
    with serving(2000) as (api, management, log):
        with contextlib.ExitStack() as stack:
            header, body, chunked, progress = [stack.enter_context(connect(api)) for _ in range(4)]
            header.sendall(b'GET /v1/models HTTP/1.1\r\nHost: ')
            body.sendall(request_header(100) + b'xx')
            chunked.sendall(b'GET /v1/models HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nx\r\n')
            progress.sendall(request_header(4096))
            until = time.monotonic() + 4
            while not select.select([progress], [], [], .05)[0]:
                assert time.monotonic() < until
                progress.sendall(b'x')
            replies = [receive(s) for s in (header, body, chunked, progress)]
            assert all(r[0:2] == (408, 'Request Timeout') for r in replies), replies
            assert all(r[2]['error']['code'] == 'request_receive_timeout' for r in replies)
        assert get(management, '/actuator/llm')[1]['scheduler']['completed'] == 0
        timeouts = [json.loads(x) for x in log.read_text().splitlines() if x.startswith('{"event":"http_timeout"')]
        assert len(timeouts) == 4, timeouts
        assert sorted(x['phase'] for x in timeouts) == ['body', 'body', 'body', 'headers']
        assert all(x['limit_ns'] == 2000000000 and x['phase_elapsed_ns'] >= x['limit_ns'] for x in timeouts)
        fixed = next(x for x in timeouts if x['declared_body_bytes'] == 100)
        advancing = next(x for x in timeouts if x['declared_body_bytes'] == 4096)
        assert fixed['body_bytes'] == 2 and advancing['body_bytes'] > 0
        assert advancing['receive_idle_ns'] < 500000000, advancing
        assert sum(x['declared_body_bytes'] is None for x in timeouts) == 2
        assert all(not x['response_started'] and not x['management'] for x in timeouts)
        # Receipt consumes 1.8s, then the fake executor needs 0.5s. Its separate
        # configured budget must start on completed input, not TCP acceptance.
        data = payload('SLOW-PREFILL')
        with connect(api) as s:
            s.sendall(request_header(len(data), b'POST', b'/v1/chat/completions') + data[:-1])
            time.sleep(1.8)
            s.sendall(data[-1:])
            status, _, result = receive(s)
            assert status == 200 and result['usage']['completion_tokens'] == 8
        assert get(management, '/actuator/llm')[1]['scheduler']['completed'] == 1
        assert log.read_text().count('"event":"http_timeout"') == 4
        print('Explicit receipt bounds, HTTP 408, progress/length diagnostics and independent execution budget: PASS')


progressing_receipt()
configured_bounds()
print('HTTP deadline tests passed; synthetic CPU only, NOT-INFERENCE')
