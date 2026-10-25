// SPDX-License-Identifier: MIT
// Check every official payload before importing any external package.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import {createRequire} from 'node:module';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const digest = data => createHash('sha256').update(data).digest('hex');
export async function load(manifest) {
  const pins = JSON.parse(fs.readFileSync(new URL('./mcp_node_pins.json', import.meta.url)));
  const local = JSON.parse(fs.readFileSync(manifest));
  assert.equal(local.schema, 1);
  assert.equal(local.implementation, pins.implementation);
  assert.equal(process.versions.node, pins.node);
  assert.equal(local.records.length, pins.packages.length);
  const roots = new Map();
  for (const pin of pins.packages) {
    const record = local.records.find(item => item.name === pin.name);
    assert(record);
    for (const [key, value] of Object.entries(pin)) assert.equal(record[key], value);
    const matrix = Object.fromEntries(Object.entries(record.files).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0));
    assert.equal(digest(JSON.stringify(matrix)), pin.payload_manifest_sha256);
    assert(path.isAbsolute(record.root));
    assert.equal(fs.realpathSync(record.root), record.root);
    const actual = [];
    function walk(directory) {
      for (const item of fs.readdirSync(directory, {withFileTypes: true})) {
        const name = path.join(directory, item.name);
        assert(!item.isSymbolicLink() && (item.isDirectory() || item.isFile()));
        if (item.isDirectory()) walk(name);
        else actual.push(path.relative(record.root, name));
      }
    }
    walk(record.root);
    assert.deepEqual(actual.sort(), Object.keys(record.files).sort());
    for (const [name, expected] of Object.entries(record.files)) {
      assert(name && !path.isAbsolute(name) && !name.split('/').includes('..'));
      const filename = path.join(record.root, name);
      assert.equal(fs.realpathSync(filename), filename);
      assert.equal(digest(fs.readFileSync(filename)), expected, filename);
    }
    const metadata = JSON.parse(fs.readFileSync(path.join(record.root, 'package.json')));
    assert.equal(metadata.name, pin.name);
    assert.equal(metadata.version, pin.version);
    roots.set(pin.name, {root: record.root, metadata});
  }
  // semver is itself pinned and verified above; resolve every declared runtime
  // dependency from its actual importer, rather than assuming a flat layout.
  const {default: semver} = await import(pathToFileURL(path.join(roots.get('semver').root, 'index.js')));
  for (const {root, metadata} of roots.values()) {
    if (metadata.engines?.node) assert(semver.satisfies(process.versions.node, metadata.engines.node));
    assert.equal(Object.keys(metadata.optionalDependencies ?? {}).length, 0);
    const require = createRequire(path.join(root, 'package.json'));
    for (const [name, range] of Object.entries({...metadata.dependencies, ...metadata.peerDependencies})) {
      const child = roots.get(name);
      assert(child && semver.satisfies(child.metadata.version, range), `${name} ${range}`);
      const entry = fs.realpathSync(require.resolve(name));
      assert(entry.startsWith(child.root+path.sep), entry);
    }
  }
  return {roots, qualification: {
    sdk: pins.sdk, protocol: pins.protocol, implementation: pins.implementation,
    versions: Object.fromEntries([...roots].map(([name, value]) => [name, value.metadata.version])),
    node: process.versions.node, executable: fs.realpathSync(process.execPath),
    verified_roots: [...roots.values()].map(value => value.root), installed: false, cache_modified: false,
    source_manifest: path.resolve(manifest), validator: fileURLToPath(import.meta.url)
  }};
}
