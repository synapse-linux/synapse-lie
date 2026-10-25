# SPDX-License-Identifier: MIT
"""Owned protocol oracle; an independent CPU fixture, not an upstream MCP server."""
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

mode, directory = sys.argv[1:3]
root = Path(directory)
lock = threading.Lock()
modern = not mode.startswith('legacy')
initialized = False
(root/'worker.json').write_text(json.dumps({'pid': os.getpid(), 'supervisor': os.getppid()}))


def send(value, fragmented=False):
    raw = json.dumps(value, ensure_ascii=False).encode()+b'\n'
    with lock:
        if fragmented:
            for i in range(0, len(raw), 7):
                os.write(1, raw[i:i+7])
        else:
            os.write(1, raw)


def reply(request, result, **extra):
    if modern and isinstance(result, dict):
        result = {'resultType': 'complete', **result}
    send({'jsonrpc': '2.0', 'id': request['id'], 'result': result, **extra}, fragmented=True)


def error(request, code, **data):
    send({'jsonrpc': '2.0', 'id': request['id'], 'error': {'code': code, 'message': 'TOP_SECRET peer diagnostic', 'data': data}})


for line in sys.stdin:
    request = json.loads(line)
    with (root/'wire.jsonl').open('a') as log:
        log.write(json.dumps(request)+'\n')
    method = request.get('method')
    if method == 'notifications/cancelled':
        (root/'cancelled.json').write_text(json.dumps(request['params']))
        continue
    if method == 'server/discover':
        assert request['params']['_meta']['io.modelcontextprotocol/protocolVersion'] == '2026-07-28'
        assert request['params']['_meta']['io.modelcontextprotocol/clientCapabilities'] == {}
        if mode == 'legacy-timeout':
            # Snapshot the probe; the reader continues with initialize.
            probe = dict(request)
            def delayed(probe=probe):
                time.sleep(.25)
                try:
                    error(probe, -32602)
                except BrokenPipeError:
                    pass
            threading.Thread(target=delayed, daemon=True).start()
        elif not modern:
            error(request, -32602)
        elif mode == 'init-modern-error':
            error(request, -32022, supported=['2025-11-25'])
        else:
            reply(request, {'supportedVersions': ['2026-07-28'], 'capabilities': None if mode == 'init-bad-caps' else {'tools': {}, 'resources': {}, 'prompts': {}}})
        continue
    if method == 'initialize':
        assert not modern and request['params']['protocolVersion'] == '2025-11-25'
        if mode == 'legacy-init-hold':
            continue
        send({'jsonrpc': '2.0', 'id': 'server-ping', 'method': 'ping'})
        ping_reply = json.loads(next(sys.stdin))
        assert ping_reply == {'jsonrpc': '2.0', 'id': 'server-ping', 'result': {}}
        reply(request, {'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}, 'resources': {}, 'prompts': {}}, 'serverInfo': {'name': 'owned-fixture', 'version': '0.1.0'}})
        continue
    if method == 'notifications/initialized':
        initialized = True
        continue
    assert modern or initialized
    if modern:
        meta = request['params']['_meta']
        assert meta['io.modelcontextprotocol/protocolVersion'] == '2026-07-28'
        assert meta['io.modelcontextprotocol/clientCapabilities'] == {}
    if method == 'test/echo':
        if mode == 'exit143':
            os._exit(143)
        reply(request, {'echo': request['params'], 'pid': os.getpid(), 'cwd': os.getcwd()})
    elif method == 'test/pause':
        time.sleep(.2)
        reply(request, {})
    elif method == 'test/progress':
        for value in (1, 2):
            send({'jsonrpc': '2.0', 'method': 'notifications/progress', 'params': {'progressToken': request['id'], 'progress': value, 'total': 2}})
        send({'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed'})
        reply(request, {})
    elif method == 'test/requests':
        send({'jsonrpc': '2.0', 'id': 0, 'method': 'sampling/createMessage', 'params': {}})
        answer = json.loads(next(sys.stdin))
        assert answer['id'] == 0 and answer['error']['code'] == -32601
        reply(request, {})
    elif method == 'test/fds':
        fds = {}
        for fd in os.listdir('/proc/self/fd'):
            try:
                fds[fd] = os.readlink('/proc/self/fd/'+fd)
            except OSError:
                pass
        reply(request, {'fds': fds})
    elif method == 'test/error':
        error(request, -32602)
    elif method == 'test/logs':
        sys.stderr.write('TOP_SECRET diagnostic\n'*6000)
        sys.stderr.flush()
        reply(request, {})
    elif method == 'test/hold':
        (root/'hold-entered').touch()
    elif method == 'test/escape':
        child = os.fork()
        if not child:
            os.setsid()
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            (root/'escaped.pid').write_text(str(os.getpid()))
            while True:
                time.sleep(.1)
        reply(request, {'child': child})
    elif method == 'test/crash':
        os._exit(23)
    elif method == 'test/wrong-id':
        send({'jsonrpc': '2.0', 'id': request['id']+1, 'result': {}})
    elif method == 'test/duplicate':
        raw = json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': {}}).encode()+b'\n'
        os.write(1, raw+raw)
    elif method == 'test/bad-progress':
        send({'jsonrpc': '2.0', 'method': 'notifications/progress', 'params': {'progressToken': request['id']+1, 'progress': 1}})
    elif method == 'test/flood':
        for _ in range(257):
            send({'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed'})
    elif method == 'test/oversized':
        os.write(1, b'x'*(256*1024))
    elif method == 'test/partial':
        os.write(1, b'{"jsonrpc":"2.0"')
        break
    elif method == 'test/input-required':
        reply(request, {'resultType': 'input_required', 'inputRequests': []})
    elif method == 'test/unknown-result':
        reply(request, {'resultType': 'not-negotiated-extension'})
    else:
        error(request, -32601)

if mode == 'term-close':
    while True:
        signal.pause()
