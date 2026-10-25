// SPDX-License-Identifier: MIT
// Explicit offline setup for a newly chosen private configuration directory.
import { constants } from 'node:fs';
import { lstat, mkdir, open, realpath, rmdir, unlink } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const sha = value => createHash('sha256').update(value).digest('hex');
const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
async function bounded(path, limit) {
  if (!isAbsolute(path) || await realpath(path) !== path) throw new Error('Use canonical installed runtime paths');
  const fd = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = await fd.stat();
    if (!info.isFile() || info.size > limit) throw new Error('Runtime input must be bounded and regular');
    const data = Buffer.alloc(info.size+1);
    let used = 0;
    while (used < data.length) {
      const { bytesRead } = await fd.read(data, used, data.length-used);
      if (!bytesRead) break;
      used += bytesRead;
    }
    if (used !== info.size) throw new Error('Runtime input changed while reading');
    return data.subarray(0, used);
  } finally { await fd.close(); }
}
async function main() {
  const args = process.argv.slice(2), directory = args[0];
  if (args.length !== 1 || !isAbsolute(directory) || resolve(directory) !== directory ||
      await realpath(dirname(directory)) !== dirname(directory))
    throw new Error('Usage: node configure.mjs /canonical/new-private-directory');
  const root = await realpath(dirname(fileURLToPath(import.meta.url)));
  const pins = JSON.parse(await bounded(join(root, 'runtime.json'), 65536));
  if (process.versions.node !== pins.node) throw new Error('Codemode Node runtime pin mismatch');
  const manifest = JSON.parse(await bounded(join(root, 'payloads.json'), 65536));
  if (manifest.schema !== 1 || manifest.node !== pins.node || !Array.isArray(manifest.records) ||
      manifest.records.length !== pins.packages.length) throw new Error('Invalid installed payload inventory');
  const records = [];
  for (const pin of pins.packages) {
    const matches = manifest.records.filter(value => value.name === pin.name);
    if (matches.length !== 1) throw new Error('Missing or duplicate installed runtime package');
    const value = matches[0];
    if (value.relative_root !== 'node_modules/'+pin.name ||
        ['version', 'integrity', 'archive_sha256', 'payload_manifest_sha256'].some(key => value[key] !== pin[key]) ||
        !object(value.files)) throw new Error('Installed runtime identity differs from pins');
    const matrix = Object.fromEntries(Object.keys(value.files).sort().map(name => [name, value.files[name]]));
    if (sha(JSON.stringify(matrix)) !== pin.payload_manifest_sha256) throw new Error('Installed file inventory differs from pins');
    const packageRoot = join(root, value.relative_root);
    if (await realpath(packageRoot) !== packageRoot) throw new Error('Installed runtime package must be canonical');
    for (const [name, expected] of Object.entries(matrix)) {
      if (!/^[A-Za-z0-9._/-]+$/.test(name) || name.split('/').some(part => !part || part === '.' || part === '..') ||
          !/^[a-f0-9]{64}$/.test(expected) || sha(await bounded(join(packageRoot, name), 16*1024*1024)) !== expected)
        throw new Error('Installed runtime payload differs from pins');
    }
    const { relative_root: ignored, ...record } = value;
    records.push({ ...record, root: packageRoot });
  }
  const host = join(root, 'host.mjs');
  await bounded(host, 1048576);
  const node = await realpath(process.execPath);
  // mkdir is exclusive. Existing configuration is never overwritten.
  await mkdir(directory, { mode: 0o700 });
  const created = [];
  try {
    const info = await lstat(directory);
    if (!info.isDirectory() || info.uid !== process.getuid() || (info.mode & 0o077))
      throw new Error('Configuration directory must be private and owned');
    const runtime = join(directory, 'runtime.json'), profile = join(directory, 'codemode.json');
    for (const [path, value] of [[runtime, { schema: 1, node: pins.node, records }],
      [profile, { schema: 1, node, host, runtime_manifest: runtime, timeout_ms: 10000 }]]) {
      const data = JSON.stringify(value)+'\n';
      if (Buffer.byteLength(data) > 65536) throw new Error('Codemode configuration exceeds its file limit');
      const fd = await open(path, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | constants.O_NOFOLLOW, 0o600);
      try {
        const identity = await fd.stat();
        created.push({ path, device: identity.dev, inode: identity.ino });
        await fd.writeFile(data);
        await fd.sync();
      } finally { await fd.close(); }
    }
    const parent = await open(directory, constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW);
    try { await parent.sync(); } finally { await parent.close(); }
    const container = await open(dirname(directory), constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW);
    try { await container.sync(); } finally { await container.close(); }
    process.stdout.write(JSON.stringify({ schema: 1, profile, runtime_manifest: runtime })+'\n');
  } catch (error) {
    for (const file of created.reverse()) {
      try {
        const current = await lstat(file.path);
        if (current.dev === file.device && current.ino === file.inode) await unlink(file.path);
      } catch { /* Preserve another path owner and the original error. */ }
    }
    try { await rmdir(directory); } catch { /* An incomplete private directory is explicit failure. */ }
    throw error;
  }
}
try { await main(); }
catch (error) {
  process.stderr.write(JSON.stringify('Cannot configure codemode: '+String(error.message ?? error))+'\n');
  process.exitCode = 1;
}
