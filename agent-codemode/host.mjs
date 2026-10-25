// SPDX-License-Identifier: MIT
// Owned protocol host for the separately pinned, unmodified Pi codemode runtime.
import { constants } from 'node:fs';
import { open, readFile, realpath } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { isAbsolute, resolve } from 'node:path';
import { Socket } from 'node:net';
import { pathToFileURL } from 'node:url';

const FRAME = 256 * 1024;
const limits = Object.freeze({ heap_bytes: 32 * 1024 * 1024, timeout_ms: 60000,
  calls: 64, output_bytes: 65536, code_bytes: 32768, tools: 1024 });
const pinsBytes = await readFile(new URL('./runtime.json', import.meta.url));
const pins = JSON.parse(pinsBytes.toString('utf8'));
const hostBytes = await readFile(new URL(import.meta.url));
if (process.versions.node !== pins.node) throw new Error('Codemode Node runtime pin mismatch');
const profilePath = process.argv[2];
const socket = new Socket({ fd: 3, readable: true, writable: true });
const pending = new Map(), workers = new Set();
let buffer = Buffer.alloc(0), active = null, stopping = false, lastId = 0, nextCall = 0;
let runtime = null, slots = 0, workersStarted = 0, workersExited = 0;
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const shape = (value, keys) => object(value) && Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key));
const digest = value => createHash('sha256').update(value).digest('hex');
function jsonValue(value, depth = 0, seen = new Set(), budget = { nodes: 0 }) {
  if (++budget.nodes > 32768 || depth > 32) throw new Error('Codemode value exceeds structural limits');
  if (value === null || typeof value === 'boolean') return;
  if (typeof value === 'number' && Number.isFinite(value) && (!Number.isInteger(value) || Number.isSafeInteger(value))) return;
  if (typeof value === 'string' && value.isWellFormed()) return;
  if (!object(value) && !Array.isArray(value)) throw new Error('Codemode value is not JSON');
  if (seen.has(value)) throw new Error('Codemode value is cyclic');
  seen.add(value);
  for (const [key, child] of Object.entries(value)) {
    if (!key.isWellFormed()) throw new Error('Codemode key is invalid');
    jsonValue(child, depth+1, seen, budget);
  }
  seen.delete(value);
}
async function boundedFile(path, limit) {
  if (!isAbsolute(path) || await realpath(path) !== path) throw new Error('Use a canonical absolute codemode file');
  const fd = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = await fd.stat();
    if (!info.isFile() || info.size > limit) throw new Error('Codemode file exceeds its limit');
    const bytes = Buffer.alloc(Math.min(limit, info.size)+1);
    let used = 0;
    while (used < bytes.length) {
      const { bytesRead } = await fd.read(bytes, used, bytes.length-used);
      if (!bytesRead) break;
      used += bytesRead;
    }
    if (used > limit || used > info.size) throw new Error('Codemode file changed beyond its limit');
    return bytes.subarray(0, used);
  } finally { await fd.close(); }
}
async function loadRuntime() {
  if (!profilePath) throw new Error('Use an absolute codemode profile');
  const profileBytes = await boundedFile(profilePath, 65536);
  const profile = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(profileBytes));
  if (!(shape(profile, ['schema', 'runtime_manifest']) || shape(profile, ['schema', 'node', 'host', 'runtime_manifest', 'timeout_ms']) ||
        (shape(profile, ['schema', 'node', 'host', 'runtime_manifest', 'timeout_ms', 'root_tools']) &&
         ['all', 'codemode'].includes(profile.root_tools))) ||
      profile.schema !== 1 || typeof profile.runtime_manifest !== 'string')
    throw new Error('Unsupported codemode host profile');
  const manifestBytes = await boundedFile(profile.runtime_manifest, 65536);
  const manifest = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(manifestBytes));
  if (manifest.schema !== 1 || manifest.node !== pins.node || !Array.isArray(manifest.records) || manifest.records.length !== pins.packages.length)
    throw new Error('Codemode qualification manifest does not match runtime pins');
  const roots = new Map();
  for (const pin of pins.packages) {
    const records = manifest.records.filter(record => record.name === pin.name);
    if (records.length !== 1) throw new Error('Duplicate or missing codemode payload');
    const record = records[0];
    if (record.version !== pin.version || record.integrity !== pin.integrity || record.archive_sha256 !== pin.archive_sha256 ||
        record.payload_manifest_sha256 !== pin.payload_manifest_sha256 || !object(record.files) ||
        typeof record.root !== 'string' || !isAbsolute(record.root) || await realpath(record.root) !== record.root)
      throw new Error('Codemode qualification identity mismatch');
    const matrix = Object.fromEntries(Object.keys(record.files).sort().map(key => [key, record.files[key]]));
    if (digest(JSON.stringify(matrix)) !== pin.payload_manifest_sha256) throw new Error('Codemode payload inventory pin mismatch');
    for (const [name, sha] of Object.entries(record.files)) {
      if (!/^[a-zA-Z0-9._/-]+$/.test(name) || name.split('/').includes('..') || !/^[a-f0-9]{64}$/.test(sha))
        throw new Error('Invalid codemode payload path/hash');
      const path = resolve(record.root, name);
      if (!path.startsWith(record.root+'/') || digest(await boundedFile(path, 16*1024*1024)) !== sha)
        throw new Error('Codemode runtime payload changed');
    }
    roots.set(pin.name, record.root);
  }
  const root = roots.get('@earendil-works/pi-codemode'), quickjs = roots.get('quickjs-wasi');
  const require = createRequire(pathToFileURL(resolve(root, 'package.json')));
  if (await realpath(require.resolve('quickjs-wasi/package.json')) !== resolve(quickjs, 'package.json'))
    throw new Error('Codemode dependency resolution leaves the qualified payload');
  if (runtime) {
    if (runtime.manifest_sha256 !== digest(manifestBytes) || runtime.profile_sha256 !== digest(profileBytes))
      throw new Error('Codemode qualification changed within the owner');
    return runtime;
  }
  const upstream = await import(pathToFileURL(resolve(root, 'dist/index.js')).href);
  // Preload before any execution can be cancelled, so a delayed loader cannot
  // create a worker after its result has already been observed by this host.
  const wasm = await upstream.loadQuickJSWasm(resolve(quickjs, 'quickjs.wasm'));
  runtime = { upstream, wasm, manifest_sha256: digest(manifestBytes), profile_sha256: digest(profileBytes) };
  return runtime;
}
async function send(value) {
  jsonValue(value);
  const bytes = Buffer.from(JSON.stringify(value)+'\n');
  if (bytes.length > FRAME) throw new Error('Codemode protocol frame exceeds its limit');
  await new Promise((accept, reject) => socket.write(bytes, error => error ? reject(error) : accept()));
}
function cancelPending(reason) {
  active?.controller.abort();
  for (const call of pending.values()) call.reject(new Error(reason));
  pending.clear();
}
function fatal(error) {
  if (stopping) return;
  stopping = true; cancelPending('Codemode core connection failed');
  process.stderr.write(`Codemode protocol failed: ${String(error.message ?? error).slice(0, 400)}\n`);
  process.exitCode = 65; socket.destroy();
}
socket.on('error', fatal);
socket.on('end', () => {
  stopping = true; cancelPending('Codemode core connection closed');
  void (async () => { await active?.done; await Promise.allSettled([...workers]); process.exit(0); })();
});
function toolCall(scope, name, args, signal) {
  if (active !== scope || scope.finished || signal.aborted) return Promise.reject(new Error('Codemode call scope ended'));
  if (++scope.calls > limits.calls) return Promise.reject(new Error('Codemode tool-call limit exceeded'));
  if (!object(args)) return Promise.reject(new Error('Codemode tool arguments must be an object'));
  jsonValue(args);
  const encoded = JSON.stringify(args);
  if (Buffer.byteLength(encoded) > 65536) return Promise.reject(new Error('Codemode tool arguments exceed their limit'));
  const snapshot = JSON.parse(encoded);
  const task = scope.tail.then(() => {
    if (active !== scope || scope.finished || signal.aborted || stopping) throw new Error('Codemode call cancelled before dispatch');
    if (nextCall === Number.MAX_SAFE_INTEGER) throw new Error('Codemode core call IDs exhausted');
    const call = ++nextCall;
    return new Promise((accept, reject) => {
      pending.set(call, { parent: scope.id, accept, reject });
      send({ protocol: 1, call, parent: scope.id, tool: { name, arguments: snapshot } }).catch(error => {
        pending.delete(call); reject(error); fatal(error);
      });
    });
  });
  scope.work.add(task);
  scope.tail = task.then(() => {}, () => {});
  task.then(() => scope.work.delete(task), () => scope.work.delete(task));
  return task;
}
function boundedResult(result) {
  let body;
  try {
    body = result.ok ? { ok: true, has_value: result.value !== undefined, value: result.value ?? null,
      output: result.output, calls: result.calls } : { ok: false, error: result.error, output: result.output, calls: result.calls };
    jsonValue(body);
    if (Buffer.byteLength(JSON.stringify(body)) <= limits.output_bytes) return { ...body, truncated: false };
  } catch (error) {
    return { ok: false, error: { kind: 'encoding', message: String(error.message).slice(0, 400) }, output: [],
      calls: result.calls, truncated: true, value_omitted: true };
  }
  const bounded = { ok: body.ok, output: [], calls: body.calls, truncated: true,
    value_omitted: body.ok, output_items_omitted: body.output.length };
  if (!body.ok) bounded.error = { kind: body.error.kind, message: body.error.message.slice(0, 400) };
  for (const item of body.output) {
    if (item.type !== 'text') continue;
    let text = item.text.slice(0, 2048);
    if (/[\uD800-\uDBFF]$/.test(text)) text = text.slice(0, -1);
    const candidate = { type: 'text', text };
    bounded.output.push(candidate);
    if (Buffer.byteLength(JSON.stringify(bounded)) > limits.output_bytes) { bounded.output.pop(); break; }
    --bounded.output_items_omitted;
  }
  return bounded;
}
async function execute(scope, params) {
  if (!runtime || !shape(params, ['code', 'tools', 'timeout_ms']) || typeof params.code !== 'string' || !params.code.isWellFormed() ||
      Buffer.byteLength(params.code) > limits.code_bytes || !Number.isInteger(params.timeout_ms) || params.timeout_ms < 1 ||
      params.timeout_ms > limits.timeout_ms || !Array.isArray(params.tools) || params.tools.length > limits.tools)
    throw new Error('Invalid bounded codemode execution');
  await loadRuntime(); // Each new worker loads code from the same pinned files.
  const names = new Set(), tools = params.tools.map(tool => {
    if (!shape(tool, ['name', 'description']) || typeof tool.name !== 'string' || !/^[A-Za-z_][A-Za-z0-9_]{0,127}$/.test(tool.name) ||
        names.has(tool.name) || typeof tool.description !== 'string' || !tool.description.isWellFormed() || Buffer.byteLength(tool.description) > 4096)
      throw new Error('Invalid codemode tool projection');
    names.add(tool.name);
    return { name: tool.name, description: tool.description, execute: (args, { signal }) => toolCall(scope, tool.name, args, signal) };
  });
  let reservation;
  const sandbox = new runtime.upstream.CodemodeSandbox({ tools, wasm: runtime.wasm, timeoutMs: params.timeout_ms,
    memoryLimitBytes: limits.heap_bytes,
    acquireWorker() {
      if (slots) throw new Error('Codemode worker capacity is still occupied');
      if (workersStarted === Number.MAX_SAFE_INTEGER) throw new Error('Codemode worker counter exhausted');
      ++slots;
      reservation = { started: false };
      const reserved = reservation;
      let released = false;
      return () => { if (released) return; released = true; --slots; if (reserved.started) ++workersExited; };
    },
    onWorkerStarted(exited) {
      reservation.started = true;
      ++workersStarted;
      const observed = exited.then(() => workers.delete(observed));
      workers.add(observed);
    },
  });
  let result;
  try { result = await sandbox.execute(params.code, { signal: scope.controller.signal }); }
  finally {
    await sandbox.close();
    // Sent C calls still own their effects even if the VM returned or aborted.
    // Queued, unsent calls observe the aborted upstream signal and do not run.
    while (scope.work.size) await Promise.allSettled([...scope.work]);
    await Promise.allSettled([...workers]);
  }
  if (slots || workers.size) throw new Error('Codemode worker retirement is not established');
  return { ...boundedResult(result), worker_retired: true, sdk_calls_retired: true,
    workers_started: workersStarted, workers_exited: workersExited, execution_replayed: false };
}
async function operation(frame) {
  const scope = { id: frame.id, controller: new AbortController(), calls: 0,
    finished: false, work: new Set(), tail: Promise.resolve() };
  active = scope;
  let finish;
  scope.done = new Promise(accept => { finish = accept; });
  try {
    let result;
    if (frame.op === 'hello' && shape(frame.params, [])) {
      const loaded = await loadRuntime();
      result = { schema: 1, engine: 'pi-codemode', version: '1.4.0', quickjs: '3.6.2',
        node: pins.node, limits, runtime_manifest_sha256: loaded.manifest_sha256,
        profile_sha256: loaded.profile_sha256, host_sha256: digest(hostBytes), runtime_pins_sha256: digest(pinsBytes) };
    } else if (frame.op === 'execute') result = await execute(scope, frame.params);
    else if (frame.op === 'shutdown' && shape(frame.params, [])) {
      await Promise.allSettled([...workers]);
      if (slots || pending.size) throw new Error('Codemode retirement is incomplete');
      result = { closed: true };
    } else throw new Error('Unsupported codemode operation');
    scope.finished = true;
    if (!stopping) await send({ protocol: 1, id: frame.id, ok: true, result });
    if (frame.op === 'shutdown' && !stopping) { stopping = true; socket.end(() => process.exit(0)); }
  } catch (error) {
    scope.controller.abort();
    while (scope.work.size) await Promise.allSettled([...scope.work]);
    await Promise.allSettled([...workers]);
    if (!stopping) await send({ protocol: 1, id: frame.id, ok: false, error: String(error.message ?? error).slice(0, 400) });
  } finally { scope.finished = true; if (active === scope) active = null; finish(); }
}
function received(frame) {
  if (!object(frame) || frame.protocol !== 1) throw new Error('Codemode protocol mismatch');
  if (Object.hasOwn(frame, 'call')) {
    if (typeof frame.ok !== 'boolean' || !shape(frame, ['protocol', 'call', 'ok', frame.ok ? 'result' : 'error']) || !Number.isSafeInteger(frame.call))
      throw new Error('Invalid codemode core reply');
    const call = pending.get(frame.call);
    if (!call || call.parent !== active?.id) throw new Error('Stale codemode core reply');
    pending.delete(frame.call);
    if (frame.ok) call.accept(frame.result); else call.reject(new Error(String(frame.error)));
    return;
  }
  if (!shape(frame, ['protocol', 'id', 'op', 'params']) || !Number.isSafeInteger(frame.id) || frame.id <= lastId ||
      typeof frame.op !== 'string' || !object(frame.params) || active || stopping) throw new Error('Invalid or overlapping codemode operation');
  lastId = frame.id;
  void operation(frame).catch(fatal);
}
socket.on('data', chunk => {
  try {
    buffer = Buffer.concat([buffer, chunk]);
    for (;;) {
      const end = buffer.indexOf(10);
      if (end < 0) { if (buffer.length >= FRAME) throw new Error('Codemode input exceeds its frame limit'); break; }
      if (end+1 > FRAME) throw new Error('Codemode input exceeds its frame limit');
      const text = new TextDecoder('utf-8', { fatal: true }).decode(buffer.subarray(0, end));
      buffer = buffer.subarray(end+1); received(JSON.parse(text));
    }
  } catch (error) { fatal(error); }
});
