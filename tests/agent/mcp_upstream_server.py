# SPDX-License-Identifier: MIT
"""Owned domain handlers on the unmodified upstream Python MCP SDK transport."""
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import socket
import sys

from mcp_upstream_environment import load

manifest, mode, directory = sys.argv[1:4]
root = Path(directory)
qualification = load(manifest, root)

import anyio
import mcp.types as types
from mcp.server.lowlevel import NotificationOptions, Server
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.stdio import stdio_server

sessions = set()


@asynccontextmanager
async def lifespan(_):
    owned = set()
    async def watch():
        while True:
            trigger = root/'upstream-notify'
            if trigger.exists():
                trigger.unlink()
                for session in tuple(sessions):
                    try:
                        await session.send_tool_list_changed()
                        result = {'sent': True, 'sdk_session': id(session)}
                    except Exception as error:
                        sessions.discard(session)
                        result = {'sent': False, 'error_type': type(error).__name__, 'sdk_session': id(session)}
                    with (root/'upstream-notifications.jsonl').open('a') as output:
                        output.write(json.dumps(result)+'\n')
                (root/'upstream-notified').touch()
            await anyio.sleep(.01)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(watch)
        try:
            yield {'sessions': owned}
        finally:
            tasks.cancel_scope.cancel()
            sessions.difference_update(owned)
            owned.clear()


class QualificationServer(Server):
    def create_initialization_options(self, notification_options=None, experimental_capabilities=None):
        return super().create_initialization_options(
            notification_options or NotificationOptions(tools_changed=True, resources_changed=True, prompts_changed=True),
            experimental_capabilities)


server = QualificationServer('lie-upstream-qualification', version='1.0.0', lifespan=lifespan)


def remember():
    context = server.request_context
    sessions.add(context.session)
    context.lifespan_context['sessions'].add(context.session)


def control(method):
    remember()
    with (root/'upstream-control.jsonl').open('a') as output:
        output.write(json.dumps({'method': method, 'pid': os.getpid(), 'sdk_session': id(server.request_context.session)})+'\n')


def revision():
    return json.loads((root/'upstream-config.json').read_text()).get('revision', 1)


@server.list_tools()
async def tools():
    control('tools/list')
    return [types.Tool(name='echo', description='Upstream echo revision '+str(revision()),
                       inputSchema={'type': 'object', 'properties': {'text': {'type': 'string'}},
                                    'required': ['text'], 'additionalProperties': False},
                       outputSchema={'type': 'object', 'properties': {'value': {'type': 'string'}, 'counter': {'type': 'integer'}},
                                     'required': ['value', 'counter'], 'additionalProperties': False}),
            types.Tool(name='mark', description='Owned filesystem effect through the actual upstream SDK.',
                       inputSchema={'type': 'object', 'additionalProperties': False})]


@server.call_tool()
async def call(name, arguments):
    remember()
    path = root/'upstream-calls.jsonl'
    count = len(path.read_text().splitlines()) if path.exists() else 0
    with path.open('a') as output:
        output.write(json.dumps({'name': name, 'arguments': arguments, 'pid': os.getpid(), 'counter': count+1,
                                 'sdk_session': id(server.request_context.session)})+'\n')
        output.flush()
        os.fsync(output.fileno())
    if name == 'mark':
        with (root/'upstream-effects.txt').open('a') as output:
            output.write('mark\n')
            output.flush()
            os.fsync(output.fileno())
        if (root/'upstream-exit-after-effect').exists():
            (root/'upstream-exit-after-effect').unlink()
            os._exit(23)
    else:
        assert name == 'echo'
    context = server.request_context
    if context.meta and context.meta.progressToken is not None:
        await context.session.send_progress_notification(context.meta.progressToken, 1, 2)
    if (root/'upstream-hold').exists():
        while not (root/'upstream-release').exists():
            await anyio.sleep(.01)
    return {'value': 'UPSTREAM:'+arguments.get('text', name), 'counter': count+1}


@server.list_resources()
async def resources():
    control('resources/list')
    return [types.Resource(uri='upstream://reference', name='Upstream reference', mimeType='text/plain')]


@server.list_resource_templates()
async def templates():
    control('resources/templates/list')
    return [types.ResourceTemplate(uriTemplate='upstream://reference/{path}', name='Upstream template')]


@server.read_resource()
async def resource(uri):
    control('resources/read')
    return [ReadResourceContents(content='UPSTREAM_RESOURCE:'+str(uri), mime_type='text/plain')]


@server.list_prompts()
async def prompts():
    control('prompts/list')
    return [types.Prompt(name='review', arguments=[types.PromptArgument(name='code', required=True)])]


@server.get_prompt()
async def prompt(name, arguments):
    control('prompts/get')
    assert name == 'review'
    return types.GetPromptResult(messages=[types.PromptMessage(role='user', content=types.TextContent(
        type='text', text='UPSTREAM_PROMPT:'+arguments['code']))])


async def main():
    (root/'upstream-environment.json').write_text(json.dumps(qualification, indent=2)+'\n')
    if mode == 'stdio':
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
        return
    import uvicorn
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    manager = StreamableHTTPSessionManager(server, json_response=mode == 'http-json', stateless=False)

    @asynccontextmanager
    async def app_lifespan(_):
        async with manager.run():
            yield

    from starlette.applications import Starlette
    from starlette.routing import Mount

    async def endpoint(scope, receive, send):
        expected = root/'upstream-bearer'
        if expected.exists():
            headers = dict(scope['headers'])
            if headers.get(b'authorization') != ('Bearer '+expected.read_text()).encode():
                await send({'type': 'http.response.start', 'status': 401, 'headers': [(b'content-length', b'0')]})
                await send({'type': 'http.response.body', 'body': b''})
                return
        await manager.handle_request(scope, receive, send)

    # Preserve /mcp exactly when routing; the upstream manager owns all JSON-RPC,
    # sessions, SSE, notification queues, cancellation and response envelopes.
    app = Starlette(routes=[Mount('/', app=endpoint)], lifespan=app_lifespan)
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen(128)
    address = listener.getsockname()
    http = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=address[1], log_level='warning', access_log=False))
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(http.serve, [listener])
        while not http.started:
            await anyio.sleep(.01)
        temporary = root/'upstream-endpoint.tmp'
        temporary.write_text(json.dumps({'url': f'http://127.0.0.1:{address[1]}/mcp', 'pid': os.getpid()}))
        temporary.replace(root/'upstream-endpoint.json')


if __name__ == '__main__':
    anyio.run(main)
