// SPDX-License-Identifier: MIT
// Owned domain handlers; upstream owns MCP codecs, dispatch and both transports.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import {Readable} from 'node:stream';
import {once} from 'node:events';
import {setTimeout as delay} from 'node:timers/promises';
import {pathToFileURL} from 'node:url';
import {load} from './mcp_node_environment.mjs';

const [manifest, mode, directory] = process.argv.slice(2);
assert(['stdio', 'http-json', 'http-sse'].includes(mode));
const root = path.resolve(directory);
const {roots, qualification} = await load(manifest);
const sdkRoot = roots.get('@modelcontextprotocol/server').root;
const {Server, createMcpHandler} = await import(pathToFileURL(path.join(sdkRoot, 'dist/index.mjs')));
const filename = name => path.join(root, name);
const readConfig = () => JSON.parse(fs.readFileSync(filename('upstream-config.json')));
const append = (name, value, durable = false) => {
  const fd = fs.openSync(filename(name), 'a', 0o600);
  try {
    fs.writeFileSync(fd, value);
    if (durable) fs.fsyncSync(fd);
  } finally { fs.closeSync(fd); }
};
const log = (name, value, durable = false) => append(name, JSON.stringify(value)+'\n', durable);
const errors = error => log('upstream-sdk-errors.jsonl', {name: error.name, message: error.message});
const instances = new Map();
let nextInstance = 0, handler, stdio, listener, stopping = false;
function factory(context) {
  assert.equal(context.era, 'modern');
  const instance = ++nextInstance;
  const server = new Server({name: 'lie-upstream-qualification', version: '1.0.0'}, {
    capabilities: {tools: {listChanged: true}, resources: {listChanged: true}, prompts: {listChanged: true}}
  });
  instances.set(instance, server);
  server.onclose = () => instances.delete(instance);
  const control = method => log('upstream-control.jsonl', {method, pid: process.pid, sdk_session: instance, era: context.era});
  const echoSchema = {type: 'object', properties: {text: {type: 'string'}}, required: ['text'], additionalProperties: false};
  const outputSchema = {type: 'object', properties: {value: {type: 'string'}, counter: {type: 'integer'}},
    required: ['value', 'counter'], additionalProperties: false};
  server.setRequestHandler('tools/list', async () => {
    control('tools/list');
    return {tools: [
      {name: 'echo', description: 'Upstream echo revision '+readConfig().revision, inputSchema: echoSchema, outputSchema},
      {name: 'mark', description: 'Owned filesystem effect through the actual upstream SDK.',
        inputSchema: {type: 'object', additionalProperties: false}}
    ]};
  });
  server.setRequestHandler('tools/call', async (request, ctx) => {
    const {name, arguments: args = {}} = request.params;
    assert(['echo', 'mark'].includes(name));
    if (name === 'echo') assert.equal(typeof args.text, 'string');
    const calls = filename('upstream-calls.jsonl');
    const counter = fs.existsSync(calls) ? fs.readFileSync(calls, 'utf8').trimEnd().split('\n').length+1 : 1;
    log('upstream-calls.jsonl', {name, arguments: args, counter, pid: process.pid, sdk_session: instance, era: context.era}, true);
    if (name === 'mark') {
      append('upstream-effects.txt', 'mark\n', true);
      if (fs.existsSync(filename('upstream-exit-after-effect'))) {
        fs.unlinkSync(filename('upstream-exit-after-effect'));
        process.exit(23);
      }
    }
    const token = ctx.mcpReq._meta?.progressToken;
    if (token !== undefined) await ctx.mcpReq.notify({method: 'notifications/progress',
      params: {progressToken: token, progress: 1, total: 2}});
    if (fs.existsSync(filename('upstream-hold'))) {
      while (!fs.existsSync(filename('upstream-release'))) {
        if (ctx.mcpReq.signal.aborted) throw ctx.mcpReq.signal.reason;
        await delay(10);
      }
    }
    return server.projectCallToolResult({content: [], structuredContent: {value: 'UPSTREAM:'+(args.text ?? name), counter}},
      name === 'echo' ? outputSchema : undefined);
  });
  server.setRequestHandler('resources/list', async () => {
    control('resources/list');
    return {resources: [{uri: 'upstream://reference', name: 'Upstream reference', mimeType: 'text/plain'}]};
  });
  server.setRequestHandler('resources/templates/list', async () => {
    control('resources/templates/list');
    return {resourceTemplates: [{uriTemplate: 'upstream://reference/{path}', name: 'Upstream template'}]};
  });
  server.setRequestHandler('resources/read', async request => {
    control('resources/read');
    return {contents: [{uri: request.params.uri, mimeType: 'text/plain', text: 'UPSTREAM_RESOURCE:'+request.params.uri}]};
  });
  server.setRequestHandler('prompts/list', async () => {
    control('prompts/list');
    return {prompts: [{name: 'review', arguments: [{name: 'code', required: true}]}]};
  });
  server.setRequestHandler('prompts/get', async request => {
    control('prompts/get');
    assert.equal(request.params.name, 'review');
    return {messages: [{role: 'user', content: {type: 'text', text: 'UPSTREAM_PROMPT:'+request.params.arguments.code}}]};
  });
  return server;
}

fs.writeFileSync(filename('upstream-environment.json'), JSON.stringify(qualification, null, 2)+'\n', {mode: 0o600});
if (mode === 'stdio') {
  const {serveStdio} = await import(pathToFileURL(path.join(sdkRoot, 'dist/stdio.mjs')));
  stdio = serveStdio(factory, {legacy: 'reject', onerror: errors});
  process.stdin.on('end', () => void shutdown());
} else {
  handler = createMcpHandler(factory, {legacy: 'reject', responseMode: mode === 'http-json' ? 'json' : 'sse', onerror: errors});
  // Protocol-neutral Node socket glue for the upstream standard Request/Response
  // API. No JSON-RPC parsing, generated reply or SDK transport override lives here.
  listener = http.createServer(async (incoming, outgoing) => {
    const controller = new AbortController();
    const abort = () => controller.abort(new Error('Owned HTTP peer disconnected'));
    incoming.once('aborted', abort);
    outgoing.once('close', abort);
    try {
      const bearer = filename('upstream-bearer');
      if (fs.existsSync(bearer) && incoming.headers.authorization !== 'Bearer '+fs.readFileSync(bearer, 'utf8')) {
        outgoing.writeHead(readConfig().denial_status ?? 401, {'Content-Length': '0'});
        outgoing.end();
        return;
      }
      const request = new Request('http://127.0.0.1:'+listener.address().port+incoming.url, {
        method: incoming.method, headers: incoming.headers, signal: controller.signal,
        ...(['GET', 'HEAD'].includes(incoming.method) ? {} : {body: Readable.toWeb(incoming), duplex: 'half'})
      });
      const response = await handler.fetch(request);
      log('upstream-http.jsonl', {method: incoming.method, mcp_method: incoming.headers['mcp-method'],
        revision: incoming.headers['mcp-protocol-version'], status: response.status,
        content_type: response.headers.get('content-type')});
      outgoing.writeHead(response.status, Object.fromEntries(response.headers));
      outgoing.flushHeaders();
      if (response.body) {
        const reader = response.body.getReader();
        try {
          while (true) {
            const {value, done} = await reader.read();
            if (done) break;
            if (!outgoing.write(value)) await once(outgoing, 'drain', {signal: controller.signal});
          }
        } finally {
          await reader.cancel().catch(() => {});
          reader.releaseLock();
        }
      }
      outgoing.end();
    } catch (error) {
      if (!controller.signal.aborted) errors(error);
      outgoing.destroy();
    }
  });
  await new Promise(resolve => listener.listen(0, '127.0.0.1', resolve));
  const endpoint = {url: 'http://127.0.0.1:'+listener.address().port+'/mcp', pid: process.pid};
  fs.writeFileSync(filename('upstream-endpoint.tmp'), JSON.stringify(endpoint));
  fs.renameSync(filename('upstream-endpoint.tmp'), filename('upstream-endpoint.json'));
}

const timer = setInterval(async () => {
  if (!fs.existsSync(filename('upstream-notify'))) return;
  fs.unlinkSync(filename('upstream-notify'));
  if (handler) {
    handler.notify.toolsChanged();
    log('upstream-notifications.jsonl', {sent: true, pid: process.pid, transport: mode});
  } else {
    for (const [instance, server] of instances) {
      try {
        await server.sendToolListChanged();
        log('upstream-notifications.jsonl', {sent: true, pid: process.pid, sdk_session: instance});
      } catch (error) { errors(error); }
    }
  }
  fs.writeFileSync(filename('upstream-notified'), '');
}, 10);

async function shutdown() {
  if (stopping) return;
  stopping = true;
  clearInterval(timer);
  await handler?.close();
  await stdio?.close();
  if (listener) {
    listener.closeAllConnections();
    await new Promise(resolve => listener.close(resolve));
  }
}
process.once('SIGTERM', () => void shutdown());
process.once('SIGINT', () => void shutdown());
