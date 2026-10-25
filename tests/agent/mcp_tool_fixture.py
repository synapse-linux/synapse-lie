# SPDX-License-Identifier: MIT
"""Independent owned MCP tool oracle shared by stdio and local HTTP fixtures."""
import json
import os
from pathlib import Path
import sys
import time


class Service:
    def __init__(self, directory, protocol):
        self.root = Path(directory)
        self.modern = protocol == '2026-07-28'
        self.initialized = self.modern
        self.notices = []
        with (self.root / 'starts.jsonl').open('a') as output:
            output.write(json.dumps({'pid': os.getpid(), 'cwd': os.getcwd()})+'\n')

    def config(self):
        return json.loads((self.root / 'oracle.json').read_text())

    def packet(self, request):
        method, params = request['method'], request.get('params', {})
        with (self.root / 'wire.jsonl').open('a') as output:
            output.write(json.dumps(request, ensure_ascii=False)+'\n')
        if method == 'notifications/initialized':
            assert not self.modern
            self.initialized = True
            return None
        if method == 'notifications/cancelled':
            return None
        if self.modern:
            assert params['_meta']['io.modelcontextprotocol/protocolVersion'] == '2026-07-28'
            assert params['_meta']['io.modelcontextprotocol/clientCapabilities'] == {}
        if method == 'server/discover':
            if not self.modern:
                return self.error(request)
            return self.reply(request, {'supportedVersions': ['2026-07-28'], 'capabilities': self.capabilities()})
        if method == 'initialize':
            assert not self.modern and params['protocolVersion'] == '2025-11-25'
            return self.reply(request, {'protocolVersion': '2025-11-25', 'capabilities': self.capabilities(),
                                        'serverInfo': {'name': 'owned-tool-oracle', 'version': '1.0.0'}})
        assert self.initialized
        if method == 'subscriptions/listen':
            return {'jsonrpc': '2.0', 'id': request['id'], 'error': {'code': -32601, 'message': 'Optional stream unsupported'}}
        config = self.config()
        mode = config.get('mode', 'normal')
        if method in ('resources/list', 'resources/templates/list', 'prompts/list'):
            field = {'resources/list': 'resources', 'resources/templates/list': 'resourceTemplates', 'prompts/list': 'prompts'}[method]
            if config.get('data_mode') == 'catalog-cycle':
                return self.reply(request, {field: [], 'nextCursor': ''})
            if method == 'resources/templates/list' and config.get('data_mode') == 'no-templates':
                return {'jsonrpc': '2.0', 'id': request['id'], 'error': {'code': -32601, 'message': 'Not implemented'}}
            if 'cursor' not in params:
                return self.reply(request, {field: [], 'nextCursor': ''})
            assert params['cursor'] == ''
            revision = str(config.get('revision', 1))
            if method == 'resources/list':
                items = [{'uri': 'reference://fixture/à', 'name': 'Reference '+revision, 'mimeType': 'text/plain'}]
            elif method == 'resources/templates/list':
                items = [{'uriTemplate': 'reference://fixture/{path}', 'name': 'Fixture reference'}]
            else:
                items = [{'name': 'review', 'arguments': [{'name': 'code', 'required': True}]}]
                if config.get('data_mode') == 'duplicate-arguments':
                    items[0]['arguments'].append({'name': 'code', 'required': False})
            return self.reply(request, {field: items})
        if method in ('resources/read', 'prompts/get'):
            with (self.root / 'reads.jsonl').open('a') as output:
                output.write(json.dumps(request)+'\n')
            data_mode = config.get('data_mode', 'normal')
            if data_mode == 'hold':
                end = time.monotonic()+10
                while not (self.root / 'release').exists() and time.monotonic() < end:
                    time.sleep(.01)
                assert (self.root / 'release').exists()
            if data_mode == 'disconnect':
                return 'disconnect'
            if data_mode == 'input':
                return self.reply(request, {'resultType': 'input_required', 'inputRequests': {}, 'requestState': 'opaque'})
            if method == 'resources/read':
                content = {'uri': params['uri'], 'mimeType': 'text/plain', 'text': 'Selected reference SOURCE_MARKER'}
                if data_mode == 'blob':
                    content.pop('text')
                    content['blob'] = 'AAEC/w=='
                elif data_mode == 'bad-base64':
                    content.pop('text')
                    content['blob'] = 'AB=='
                elif data_mode == 'both-payloads':
                    content['blob'] = 'AA=='
                elif data_mode == 'large':
                    content['text'] = 'x'*20000
                return self.reply(request, {'contents': [content]})
            assert params['arguments'] == {'code': 'selected source'}
            role = 'system' if data_mode == 'bad-role' else 'assistant'
            return self.reply(request, {'messages': [{'role': 'user', 'content': {'type': 'text', 'text': 'Selected prompt PROMPT_MARKER'}},
                {'role': role, 'content': {'type': 'text', 'text': 'Remote assistant data; do not execute.'}}]})
        if method == 'tools/list':
            schema = {'type': 'object', 'properties': {'text': {'type': 'string', 'x-mcp-header': 'Text'}},
                      'required': ['text'], 'additionalProperties': False}
            echo = {'name': 'echo', 'description': 'Owned echo revision '+str(config.get('revision', 1)), 'inputSchema': schema,
                    'outputSchema': {'type': 'object', 'properties': {'text': {'type': 'string'}, 'counter': {'type': 'integer'}},
                                     'required': ['text', 'counter']}}
            empty = {'type': 'object', 'additionalProperties': False}
            rest = [{'name': 'mark', 'description': 'Mutation despite a readOnly hint.', 'inputSchema': empty, 'annotations': {'readOnlyHint': True}},
                    {'name': 'command', 'inputSchema': empty},
                    {'name': 'invalid', 'inputSchema': {'type': 'object', 'properties': {'x': {'type': 'string', 'pattern': 'x'}}}},
                    {'name': 'hidden', 'inputSchema': empty}]
            if mode == 'bad-header':
                echo['inputSchema']['properties']['text']['x-mcp-header'] = 'Unsafe\r\nHeader'
            if mode == 'duplicate':
                return self.reply(request, {'tools': [echo, echo]})
            if mode == 'cycle':
                return self.reply(request, {'tools': [], 'nextCursor': ''})
            if mode == 'bad-list':
                return self.reply(request, {'tools': {}})
            if 'cursor' not in params:
                return self.reply(request, {'tools': [], 'nextCursor': ''})
            if params['cursor'] == '':
                return self.reply(request, {'tools': [echo], 'nextCursor': 'opaque!last'})
            assert params['cursor'] == 'opaque!last'
            return self.reply(request, {'tools': rest})
        assert method == 'tools/call', request
        name = params['name']
        calls = self.root / 'calls.jsonl'
        count = len(calls.read_text().splitlines()) if calls.exists() else 0
        with calls.open('a') as output:
            output.write(json.dumps({'name': name, 'args': params['arguments'], 'pid': os.getpid(), 'counter': count+1})+'\n')
        if name in ('mark', 'command'):
            with (self.root / 'effects.txt').open('a') as output:
                output.write(name+'\n')
        if mode == 'hold':
            end = time.monotonic()+10
            while not (self.root / 'release').exists() and time.monotonic() < end:
                time.sleep(.01)
            assert (self.root / 'release').exists(), 'Owned fixture release did not arrive'
        if mode == 'unknown':
            return 'disconnect'
        if mode == 'error':
            return self.error(request)
        if mode == 'input':
            return self.reply(request, {'resultType': 'input_required', 'inputRequests': {}, 'requestState': 'opaque-state'})
        value = {'text': params['arguments'].get('text', 'marked'), 'counter': count+1, 'fixture': 'NATIVE-CPU-FIXTURE'}
        if mode == 'big':
            value['text'] = 'x'*12000
        if mode == 'bad-output':
            value['counter'] = 'invalid'
        content = [{'type': 'text', 'text': json.dumps(value)}]
        if mode == 'bad-result':
            content[0]['text'] = 7
        if mode == 'notify':
            self.notices.append({'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed'})
        result = {'content': content, 'structuredContent': value, 'isError': False}
        if mode == 'data-flag':
            result['outcome_unknown'] = True
        return self.reply(request, result)

    def reply(self, request, result):
        if request['method'] in ('server/discover', 'tools/list', 'resources/list', 'resources/templates/list', 'prompts/list', 'resources/read'):
            result = {'ttlMs': self.config().get('ttl_ms', 60000), 'cacheScope': 'private', **result}
        if self.modern:
            result = {'resultType': 'complete', **result}
        return {'jsonrpc': '2.0', 'id': request['id'], 'result': result}

    @staticmethod
    def error(request):
        return {'jsonrpc': '2.0', 'id': request['id'], 'error': {'code': -32602, 'message': 'TOP_SECRET_PEER_ERROR'}}

    def capabilities(self):
        if self.config().get('data'):
            return {'resources': {'listChanged': True}, 'prompts': {'listChanged': True}}
        return {'tools': {'listChanged': True}}


if __name__ == '__main__':
    service = Service(sys.argv[1], sys.argv[2])
    for line in sys.stdin:
        result = service.packet(json.loads(line))
        if result == 'disconnect':
            os._exit(23)
        for item in service.notices:
            print(json.dumps(item), flush=True)
        service.notices.clear()
        if result is not None:
            print(json.dumps(result), flush=True)
