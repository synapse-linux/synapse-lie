# SPDX-License-Identifier: MIT
"""Owned live tool/data oracle assembled from the independent CPU fixtures."""
import json
import os
from pathlib import Path
import sys
import threading
import time

from mcp_tool_fixture import Service as ToolService
from mcp_subscription_fixture import Service as NotificationService, stream


class Service(ToolService):
    def __init__(self, root, protocol):
        super().__init__(root, protocol)
        self.events = NotificationService(root, self.modern, 'normal')
        self.emitted = threading.Event()
        self.emission = 0
        self.events.notification_emitted = self.note_emission

    def note_emission(self):
        self.emission += 1
        pending = self.root/'emitted.tmp'
        pending.write_text(str(self.emission))
        pending.replace(self.root/'notification-emitted')
        self.emitted.set()

    def capabilities(self):
        if 'capabilities' in self.config():
            return self.config()['capabilities']
        return {'tools': {'listChanged': True}, 'resources': {'listChanged': True, 'subscribe': True},
                'prompts': {'listChanged': True}}

    def stream(self, handler):
        if not self.modern:
            assert handler.headers['Mcp-Session-Id'] == 'owned-session'
            assert handler.headers['Mcp-Protocol-Version'] == '2025-11-25'
        stream(handler, self.events)

    def invalidate(self):
        pending = self.root/'notice.tmp'
        pending.write_text(json.dumps({'event': 'list'}))
        self.emitted.clear()
        pending.replace(self.root/'event.json')
        end = time.monotonic()+3
        assert self.emitted.wait(max(0, end-time.monotonic())), 'Owned notification stream did not emit the signal'

    def packet(self, request):
        method = request.get('method')
        if method in ('subscriptions/listen', 'resources/subscribe', 'resources/unsubscribe', 'notifications/cancelled'):
            return self.events.packet(request)
        result = super().packet(request)
        config = self.config()
        if method == 'tools/list' and 'cursor' not in request['params'] and config.get('change_during_list'):
            self.invalidate()
        if self.notices:
            self.notices.clear()
            self.invalidate()
        if isinstance(result, dict) and 'result' in result:
            value = result['result']
            if method == 'server/discover':
                for key, setting in (('ttlMs', 'discovery_ttl_ms'), ('cacheScope', 'discovery_scope')):
                    if setting in config:
                        value[key] = config[setting]
                    if config.get('omit_discovery_'+key):
                        value.pop(key, None)
                if 'supported_versions' in config:
                    value['supportedVersions'] = config['supported_versions']
                if 'discovery_result_type' in config:
                    value['resultType'] = config['discovery_result_type']
                if 'server_info' in config:
                    value.setdefault('_meta', {})['io.modelcontextprotocol/serverInfo'] = config['server_info']
                if 'discovery_instructions' in config:
                    value['instructions'] = config['discovery_instructions']
                if config.get('discovery_error'):
                    return {'jsonrpc': '2.0', 'id': request['id'], 'error': {'code': config['discovery_error'], 'message': 'Owned discovery error'}}
            if method == 'resources/read':
                if 'read_ttl_ms' in config:
                    value['ttlMs'] = config['read_ttl_ms']
                if 'read_scope' in config:
                    value['cacheScope'] = config['read_scope']
                for key in ('ttlMs', 'cacheScope'):
                    if config.get('omit_read_'+key):
                        value.pop(key, None)
                for content in value.get('contents', []):
                    if 'text' in content:
                        content['text'] += ' revision '+str(config.get('revision', 1))
                        if config.get('read_bytes'):
                            content['text'] = 'x'*config['read_bytes']
            if method == 'tools/list':
                if config.get('remove_echo'):
                    value['tools'] = [tool for tool in value['tools'] if tool['name'] != 'echo']
                if 'page_ttl_ms' in config and 'cursor' in request['params']:
                    value['ttlMs'] = config['page_ttl_ms']
                if config.get('mixed_scope'):
                    value['cacheScope'] = 'public' if 'cursor' not in request['params'] else 'private'
            if method == 'prompts/list' and value.get('prompts'):
                value['prompts'][0]['description'] = 'Prompt revision '+str(config.get('revision', 1))
        return result


def main():
    root = Path(sys.argv[1])
    service = Service(root, sys.argv[2])
    done = threading.Event()
    lock = threading.Lock()

    def send(value):
        raw = json.dumps(value, ensure_ascii=False).encode()+b'\n'
        with lock:
            while raw:
                written = os.write(1, raw)
                raw = raw[written:]

    def watch():
        while not done.wait(.005):
            value = service.events.trigger()
            if value == 'disconnect':
                os._exit(23)
            if value:
                send(value)
                service.note_emission()

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        for line in sys.stdin:
            result = service.packet(json.loads(line))
            if result == 'listen':
                send(service.events.acknowledge())
            elif result == 'disconnect':
                os._exit(23)
            elif result is not None:
                send(result)
    finally:
        done.set()
        thread.join(timeout=1)


if __name__ == '__main__':
    main()
