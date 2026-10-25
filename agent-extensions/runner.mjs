// SPDX-License-Identifier: MIT
import { readFile, realpath, open } from 'node:fs/promises';
import { dirname, isAbsolute, relative, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';
import { Socket } from 'node:net';

const LIMIT = 256 * 1024, NESTED_LIMIT = 64;
const hooks = ['before_request', 'after_request', 'before_tool', 'after_tool'];
const pins = JSON.parse(await readFile(new URL('./runtime.json', import.meta.url), 'utf8'));
if (process.versions.node !== pins.node) throw new Error('Node runtime pin mismatch');
const manifestPath = process.argv[2];
if (!manifestPath || !isAbsolute(manifestPath)) throw new Error('Use an absolute plugin manifest');
const socket = new Socket({ fd: 3, readable: true, writable: true });
const pending = new Map();
const scopes = new Map();
let buffer = Buffer.alloc(0), active = null, lastId = 0, nextCall = 0, loaded = null, stopping = false;
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
function shape(value, keys) {
  return object(value) && Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key));
}
function jsonValue(value, depth = 0, seen = new Set(), budget = { nodes: 0 }) {
  if (++budget.nodes > 32768 || depth > 32) throw new Error('Plugin value exceeds structural limits');
  if (value === null || typeof value === 'boolean') return;
  if (typeof value === 'number' && Number.isFinite(value) && (!Number.isInteger(value) || Number.isSafeInteger(value))) return;
  if (typeof value === 'string' && value.isWellFormed()) return;
  if (!object(value) && !Array.isArray(value)) throw new Error('Plugin returned a non-JSON value');
  if (seen.has(value)) throw new Error('Plugin returned a cyclic value');
  seen.add(value);
  for (const [key, child] of Object.entries(value)) {
    if (!key.isWellFormed()) throw new Error('Plugin returned an invalid key');
    jsonValue(child, depth + 1, seen, budget);
  }
  seen.delete(value);
}
async function send(frame) {
  jsonValue(frame);
  const data = Buffer.from(JSON.stringify(frame)+'\n');
  if (data.length > LIMIT) throw new Error('Plugin result exceeds frame limit');
  await new Promise((accept, reject) => socket.write(data, error => error ? reject(error) : accept()));
}
function fatal(error) {
  if (stopping) return;
  stopping = true;
  process.stderr.write(`Plugin protocol failed: ${String(error.message ?? error).slice(0, 400)}\n`);
  socket.destroy(); process.exitCode = 65;
  // The C owner still waits for actual exit and terminates this owned group.
}
socket.on('error', fatal);
socket.on('end', () => { stopping = true; process.exit(0); });
async function boundedFile(path, limit) {
  const file = await open(path, 'r');
  try {
    const info = await file.stat();
    if (!info.isFile() || info.size > limit) throw new Error('Plugin file exceeds its byte limit');
    const bytes = Buffer.alloc(limit + 1);
    let used = 0;
    while (used < bytes.length) {
      const { bytesRead } = await file.read(bytes, used, bytes.length-used);
      if (!bytesRead) break;
      used += bytesRead;
    }
    if (used > limit) throw new Error('Plugin file changed beyond its byte limit');
    return bytes.subarray(0, used);
  } finally { await file.close(); }
}
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
async function load() {
  if (loaded) return loaded;
  const manifestBytes = await boundedFile(manifestPath, 65536);
  const manifest = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(manifestBytes));
  if (!shape(manifest, ['schema', 'id', 'version', 'api', 'entry', 'dependencies']) || manifest.schema !== 1 || manifest.api !== 1 ||
      typeof manifest.id !== 'string' || !/^[a-z][a-z0-9-]{0,63}$/.test(manifest.id) ||
      typeof manifest.version !== 'string' || !/^\d+\.\d+\.\d+(?:-[a-z0-9.-]+)?$/.test(manifest.version) ||
      typeof manifest.entry !== 'string' || !manifest.entry.startsWith('./') || !/\.(?:mjs|js)$/.test(manifest.entry) ||
      !object(manifest.dependencies) || Object.keys(manifest.dependencies).length > 32) throw new Error('Unsupported plugin manifest');
  const root = await realpath(dirname(manifestPath));
  const entry = await realpath(resolve(root, manifest.entry));
  const offset = relative(root, entry);
  if (!offset || offset === '..' || offset.startsWith('..'+sep) || isAbsolute(offset)) throw new Error('Plugin entry leaves its package');
  const entryBytes = await boundedFile(entry, 1024 * 1024);
  for (const [name, version] of Object.entries(manifest.dependencies)) {
    if (name.length > 214 || !/^(?:@[a-z0-9][a-z0-9._-]*\/)?[a-z0-9][a-z0-9._-]*$/.test(name) || typeof version !== 'string' || !/^\d+\.\d+\.\d+(?:-[a-z0-9.-]+)?$/.test(version)) throw new Error('Dependencies need exact package versions');
    // Check package metadata in Node's ancestor node_modules search path.
    // require.resolve would reject valid import-only conditional exports.
    let directory = dirname(entry), found = false;
    for (;;) {
      try {
        const path = resolve(directory, 'node_modules', name, 'package.json');
        const metadata = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(await boundedFile(path, 65536)));
        if (metadata.name !== name || metadata.version !== version) throw new Error('Plugin dependency version mismatch');
        found = true; break;
      } catch (error) { if (error.code !== 'ENOENT') throw error; }
      const parent = dirname(directory); if (parent === directory) break; directory = parent;
    }
    if (!found) throw new Error('Plugin dependency metadata is unavailable');
  }
  const plugin = (await import(pathToFileURL(entry).href)).default;
  if (!object(plugin) || plugin.api !== 1 || Object.keys(plugin).some(key => !['api', 'tools', 'hooks', 'prompt', 'context', 'session', 'cleanup'].includes(key)) ||
      (plugin.tools !== undefined && !Array.isArray(plugin.tools)) || (plugin.tools?.length ?? 0) > 32) throw new Error('Unsupported plugin API');
  const catalog = [], names = new Set(), tools = new Map();
  for (const tool of plugin.tools ?? []) {
    if (!shape(tool, ['name', 'description', 'parameters', 'effect', 'execute']) || typeof tool.name !== 'string' ||
        !/^[a-z][a-z0-9_]{0,47}$/.test(tool.name) || names.has(tool.name) || typeof tool.description !== 'string' ||
        tool.description.length > 4096 || !object(tool.parameters) || !['read', 'write', 'command'].includes(tool.effect) || typeof tool.execute !== 'function') throw new Error('Invalid plugin tool registration');
    jsonValue(tool.parameters); names.add(tool.name);
    catalog.push({ name: tool.name, description: tool.description, parameters: JSON.parse(JSON.stringify(tool.parameters)), effect: tool.effect });
    tools.set(tool.name, tool.execute.bind(tool));
  }
  if (plugin.hooks !== undefined && (!object(plugin.hooks) || Object.entries(plugin.hooks).some(([name, fn]) => !hooks.includes(name) || typeof fn !== 'function'))) throw new Error('Unsupported plugin hook');
  for (const name of ['prompt', 'context', 'session', 'cleanup']) if (plugin[name] !== undefined && typeof plugin[name] !== 'function') throw new Error('Invalid plugin callback');
  const bindings = { tools, hooks: {} };
  for (const name of hooks) if (plugin.hooks?.[name]) bindings.hooks[name] = plugin.hooks[name].bind(plugin.hooks);
  for (const name of ['prompt', 'context', 'session', 'cleanup']) if (plugin[name]) bindings[name] = plugin[name].bind(plugin);
  loaded = { bindings, descriptor: { protocol: 1, api: 1, nested_operations: 1, node: process.versions.node, id: manifest.id, version: manifest.version,
    manifest_sha256: digest(manifestBytes), entry_sha256: digest(entryBytes), tools: catalog, hooks: Object.keys(plugin.hooks ?? {}),
    contributions: ['prompt', 'context'].filter(name => typeof plugin[name] === 'function'), session_events: !!plugin.session } };
  return loaded;
}
function contextFor(id) {
  return Object.freeze({ workspace: process.cwd(), tools: Object.freeze({
    call(name, arguments_) {
      const scope = scopes.get(id);
      if (!scope || !scope.allowTools || typeof name !== 'string' || !name || name.length > 128 || !object(arguments_)) return Promise.reject(new Error('Core tool call is outside its operation scope'));
      if (++scope.calls > NESTED_LIMIT) return Promise.reject(new Error('Plugin nested-call limit exceeded'));
      jsonValue(arguments_);
      const snapshot = JSON.parse(JSON.stringify(arguments_));
      // One transmitted SDK request per scope. Siblings cannot overtake a
      // nested operation; IDs are assigned in actual transmission order.
      const promise = scope.tail.then(() => {
        if (!scopes.has(id) || nextCall === Number.MAX_SAFE_INTEGER) throw new Error('Core tool call scope or ID exhausted');
        const call = ++nextCall;
        return new Promise((accept, reject) => {
          pending.set(call, { parent: id, accept, reject });
          send({ protocol: 1, call, parent: id, tool: { name, arguments: snapshot } }).catch(error => {
            pending.delete(call); reject(error); fatal(error);
          });
        });
      });
      scope.work.add(promise);
      scope.tail = promise.then(() => {}, () => {});
      promise.then(() => scope.work.delete(promise), () => scope.work.delete(promise));
      return promise;
    },
  }) });
}
function finishScope(scope) {
  if (active !== scope) throw new Error('Plugin operation stack mismatch');
  scopes.delete(scope.id); active = scope.parent;
}
async function operation(frame) {
  const { id, op, params } = frame;
  const scope = { id, calls: 0, allowTools: !['hello', 'shutdown', 'session'].includes(op),
    parent: active, work: new Set(), tail: Promise.resolve() };
  scopes.set(id, scope); active = scope;
  try {
    const { bindings, descriptor } = await load();
    const context = contextFor(id);
    let result;
    if (op === 'hello') result = descriptor;
    else if (op === 'tool') {
      if (!shape(params, ['name', 'arguments']) || !object(params.arguments)) throw new Error('Invalid tool invocation');
      const tool = bindings.tools.get(params.name);
      if (!tool) throw new Error('Plugin tool is unavailable');
      result = { value: await tool(params.arguments, context) };
    } else if (op === 'hook') {
      if (!shape(params, ['name', 'value']) || !hooks.includes(params.name) || !object(params.value)) throw new Error('Invalid hook invocation');
      const hook = bindings.hooks[params.name];
      result = { value: hook ? await hook(params.value, context) : params.value };
    } else if (op === 'contribute') {
      if (!shape(params, ['kind']) || !['prompt', 'context'].includes(params.kind)) throw new Error('Invalid contribution request');
      const items = bindings[params.kind] ? await bindings[params.kind](context) : [];
      if (!Array.isArray(items) || items.length > 32 || items.some(item => !shape(item, ['label', 'text']) ||
          typeof item.label !== 'string' || item.label.length > 128 || typeof item.text !== 'string' || item.text.length > 32768)) throw new Error('Invalid plugin contributions');
      result = { items };
    } else if (op === 'session') { await bindings.session?.(params, context); result = { accepted: true }; }
    else if (op === 'shutdown') { await bindings.cleanup?.(); result = { closed: true }; }
    else throw new Error('Unsupported plugin operation');
    while (scope.work.size) await Promise.allSettled([...scope.work]);
    finishScope(scope);
    await send({ protocol: 1, id, ok: true, result });
    if (op === 'shutdown') { stopping = true; socket.end(() => process.exit(0)); }
  } catch (error) {
    // A failing plugin cannot leave SDK calls running beyond its final result.
    if (scope.work.size) { fatal(error); return; }
    try {
      if (scopes.has(id)) finishScope(scope);
      await send({ protocol: 1, id, ok: false, error: String(error.message ?? error).slice(0, 400) });
    }
    catch (writeError) { fatal(writeError); }
  }
}
function frameReceived(frame) {
  if (!object(frame) || frame.protocol !== 1) throw new Error('Protocol version mismatch');
  if (Object.hasOwn(frame, 'call')) {
    if (!shape(frame, ['protocol', 'call', 'ok', frame.ok ? 'result' : 'error']) || typeof frame.ok !== 'boolean' || !Number.isSafeInteger(frame.call)) throw new Error('Invalid core call result');
    const call = pending.get(frame.call);
    if (!call || call.parent !== active?.id) throw new Error('Stale core call result');
    pending.delete(frame.call);
    if (frame.ok) call.accept(frame.result); else call.reject(new Error(String(frame.error)));
    return;
  }
  const nested = Object.hasOwn(frame, 'parent_call');
  const parent = nested ? pending.get(frame.parent_call) : null;
  if (!shape(frame, nested ? ['protocol', 'id', 'op', 'params', 'parent_call'] : ['protocol', 'id', 'op', 'params']) ||
      !Number.isSafeInteger(frame.id) || frame.id <= lastId || typeof frame.op !== 'string' || !object(frame.params) || stopping ||
      (nested ? !Number.isSafeInteger(frame.parent_call) || !parent || parent.parent !== active?.id ||
        !['tool', 'hook'].includes(frame.op) || scopes.size >= 16 : !!active)) throw new Error('Invalid or overlapping operation');
  lastId = frame.id; void operation(frame);
}
socket.on('data', chunk => {
  try {
    buffer = Buffer.concat([buffer, chunk]);
    for (;;) {
      const end = buffer.indexOf(10);
      if (end < 0) { if (buffer.length >= LIMIT) throw new Error('Core frame exceeds its byte limit'); break; }
      if (end + 1 > LIMIT) throw new Error('Core frame exceeds its byte limit');
      const text = new TextDecoder('utf-8', { fatal: true }).decode(buffer.subarray(0, end));
      buffer = buffer.subarray(end + 1);
      frameReceived(JSON.parse(text));
    }
  } catch (error) { fatal(error); }
});
