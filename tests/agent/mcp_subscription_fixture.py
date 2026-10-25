# SPDX-License-Identifier: MIT
"""Independent owned subscription oracle; no upstream server or SDK dependency."""
import json
import os
from pathlib import Path
import socket
import select
import sys
import threading
import time


class Service:
    def __init__(self, root, modern, mode):
        self.root, self.modern, self.mode = Path(root), modern, mode
        self.lock = threading.Lock()
        self.listener = 0
        self.notifications = {}
        self.cancelled = False
        self.replies = []
        self.subscription_uris = []

    def log(self, request):
        with self.lock, (self.root / 'wire.jsonl').open('a') as output:
            output.write(json.dumps(request)+'\n')

    def response(self, request, result):
        return {'jsonrpc': '2.0', 'id': request['id'], 'result': {'resultType': 'complete', **result} if self.modern else result}

    def error(self, request):
        return {'jsonrpc': '2.0', 'id': request['id'], 'error': {'code': -32601, 'message': 'TOP_SECRET_PEER_ERROR'}}

    def notice(self, method, **params):
        if self.modern:
            params['_meta'] = {'io.modelcontextprotocol/subscriptionId': self.listener}
        return {'jsonrpc': '2.0', 'method': method, 'params': params}

    def acknowledge(self):
        result = self.notice('notifications/subscriptions/acknowledged', notifications=self.notifications)
        if self.mode == 'wrong-id':
            result['params']['_meta']['io.modelcontextprotocol/subscriptionId'] += 1
        elif self.mode == 'expanded':
            result['params']['notifications'] = {**self.notifications, 'promptsListChanged': True}
        elif self.mode == 'bad-ack':
            result['params']['notifications'] = {'toolsListChanged': 'yes'}
        elif self.mode == 'subset':
            result['params']['notifications'] = {'toolsListChanged': True}
        return result

    def trigger(self):
        path = self.root / 'event.json'
        if not path.exists():
            return None
        value = json.loads(path.read_text())
        path.unlink()
        event = value['event']
        if event == 'disconnect':
            return 'disconnect'
        if event.startswith('end'):
            result = {'jsonrpc': '2.0', 'id': self.listener, 'result': {'resultType': 'complete', '_meta': {'io.modelcontextprotocol/subscriptionId': self.listener}}}
            if event == 'end-type':
                result['result']['resultType'] = 7
            elif event == 'end-input':
                result['result']['resultType'] = 'input_required'
            elif event == 'end-id':
                result['id'] = str(self.listener)
            elif event == 'end-meta':
                del result['result']['_meta']
            return result
        if event == 'error-meta':
            return {'jsonrpc': '2.0', 'id': self.listener, 'error': {'code': -32601, 'message': 'TOP_SECRET'}}
        if event == 'duplicate-ack':
            return self.acknowledge()
        if event == 'bad-json':
            return 'bad-json'
        if event == 'ping' or event == 'sampling':
            return {'jsonrpc': '2.0', 'id': 'server-'+str(value['index']), 'method': 'ping' if event == 'ping' else 'sampling/createMessage', 'params': {}}
        if event in ('progress', 'zero-progress'):
            token = json.loads((self.root/'ordinary-id.json').read_text())['id'] if event == 'progress' else 0
            return {'jsonrpc': '2.0', 'method': 'notifications/progress', 'params': {'progressToken': token, 'progress': 1, 'total': 2}}
        if event == 'resource':
            return self.notice('notifications/resources/updated', uri=value.get('uri', 'reference://one'))
        notice = self.notice('notifications/tools/list_changed')
        if event == 'bad-id':
            notice['params']['_meta']['io.modelcontextprotocol/subscriptionId'] += 1
        if event == 'unrequested':
            notice = self.notice('notifications/prompts/list_changed')
        if event == 'null-id':
            notice['id'] = None
        if event == 'missing-meta':
            del notice['params']['_meta']
        return notice

    def packet(self, request):
        self.log(request)
        method = request.get('method')
        params = request.get('params', {})
        if method is None:
            self.replies.append(request)
            (self.root / 'reply-count').write_text(str(len(self.replies)))
            return None
        if method == 'notifications/initialized':
            return None
        if method == 'notifications/cancelled':
            if params['requestId'] == self.listener:
                self.cancelled = True
                (self.root / 'cancelled.json').write_text(json.dumps(params))
            return None
        if self.modern:
            assert params['_meta']['io.modelcontextprotocol/protocolVersion'] == '2026-07-28'
            assert params['_meta']['io.modelcontextprotocol/clientCapabilities'] == {}
        if method == 'server/discover':
            return self.response(request, {'supportedVersions': ['2026-07-28'], 'capabilities': {'tools': {'listChanged': True}, 'resources': {'subscribe': True}}})
        if method == 'initialize':
            return self.response(request, {'protocolVersion': '2025-11-25', 'serverInfo': {'name': 'owned-subscription', 'version': '1.0.0'},
                                           'capabilities': {'tools': {'listChanged': True}, 'resources': {'subscribe': True}}})
        if method == 'resources/subscribe':
            if self.mode == 'unsupported':
                return self.error(request)
            self.subscription_uris.append(params['uri'])
            return self.response(request, {})
        if method == 'resources/unsubscribe':
            assert params['uri'] in self.subscription_uris
            self.subscription_uris.remove(params['uri'])
            return self.response(request, {})
        if method == 'subscriptions/listen':
            if self.mode == 'unsupported':
                return self.error(request)
            self.listener = request['id']
            self.notifications = params['notifications']
            self.cancelled = False
            (self.root / 'listened.json').write_text(json.dumps({'id': self.listener}))
            return 'listen'
        if method == 'test/hold':
            (self.root/'ordinary-id.json').write_text(json.dumps({'id': request['id']}))
            (self.root / 'ordinary-started').touch()
            end = time.monotonic()+5
            while not (self.root / 'release').exists() and time.monotonic() < end:
                time.sleep(.005)
            assert (self.root / 'release').exists()
        assert method in ('test/hold', 'test/echo', 'test/wrong-stream')
        return self.response(request, {'echo': method})


def stdio(root, mode):
    service = Service(root, not mode.startswith('legacy'), mode.removeprefix('legacy-'))
    write_lock = threading.Lock()
    done = threading.Event()

    def send(value):
        with write_lock:
            os.write(1, json.dumps(value).encode()+b'\n')

    def watch():
        while not done.wait(.005):
            try:
                value = service.trigger()
                if value == 'disconnect':
                    os._exit(23)
                if value == 'bad-json':
                    with write_lock:
                        os.write(1, b'{invalid json}\n')
                elif value:
                    send(value)
            except FileNotFoundError:
                return

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        for line in sys.stdin:
            request = json.loads(line)
            result = service.packet(request)
            if result == 'listen':
                if service.mode == 'before-ack':
                    send(service.notice('notifications/tools/list_changed'))
                if service.mode != 'missing-ack':
                    send(service.acknowledge())
            elif result is not None:
                send(result)
            if service.cancelled and service.mode == 'late':
                send(service.notice('notifications/tools/list_changed'))
                service.cancelled = False
    finally:
        done.set()
        thread.join(timeout=1)


def stream(handler, service):
    handler.send_response(200)
    handler.send_header('Content-Type', 'text/event-stream')
    handler.send_header('Connection', 'close')
    handler.end_headers()
    handler.wfile.write(b': opened\n\n')
    handler.wfile.flush()
    try:
        if service.modern:
            if service.mode == 'before-ack':
                emit(handler, service.notice('notifications/tools/list_changed'))
            if service.mode != 'missing-ack':
                emit(handler, service.acknowledge())
        (service.root / 'stream-opened').touch()
        end = time.monotonic()+8
        while time.monotonic() < end:
            if select.select([handler.connection], [], [], .005)[0]:
                if not handler.connection.recv(1, socket.MSG_PEEK):
                    break
            value = service.trigger()
            if value == 'disconnect':
                break
            if value == 'bad-json':
                handler.wfile.write(b'data: {bad}\n\n')
                handler.wfile.flush()
            elif value:
                emit(handler, value)
                if hasattr(service, 'notification_emitted'):
                    service.notification_emitted()
    except (BrokenPipeError, ConnectionResetError):
        pass
    finally:
        (service.root / 'stream-closed').touch()
        handler.close_connection = True


def emit(handler, value):
    raw = b'data: '+json.dumps(value).encode()+b'\n\n'
    for i in range(0, len(raw), 7):
        handler.wfile.write(raw[i:i+7])
    handler.wfile.flush()


if __name__ == '__main__':
    stdio(Path(sys.argv[2]), sys.argv[1])
