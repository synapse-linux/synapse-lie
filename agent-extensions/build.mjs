// SPDX-License-Identifier: MIT
import { readFile, mkdir, writeFile, copyFile } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
const root = dirname(fileURLToPath(import.meta.url));
const [compiler, destination] = process.argv.slice(2);
if (!compiler || !destination) throw new Error('Usage: node build.mjs /absolute/tsc.js /absolute/output');
const pins = JSON.parse(await readFile(resolve(root, 'runtime.json'), 'utf8'));
if (process.versions.node !== pins.node) throw new Error('Node runtime pin mismatch');
const metadata = JSON.parse(await readFile(resolve(dirname(compiler), '..', 'package.json'), 'utf8'));
if (metadata.name !== 'typescript' || metadata.version !== pins.typescript) throw new Error('TypeScript compiler pin mismatch');
await new Promise((accept, reject) => {
  const child = spawn(process.execPath, [compiler, '--project', resolve(root, 'tsconfig.json'), '--outDir', destination], { stdio: 'inherit' });
  child.once('error', reject);
  child.once('exit', (code, signal) => code === 0 ? accept() : reject(new Error(`TypeScript build failed (${code ?? signal})`)));
});
await mkdir(destination, { recursive: true });
await writeFile(resolve(destination, 'package.json'), JSON.stringify({ type: 'module', license: 'MIT' })+'\n');
for (const name of ['workspace-audit', 'text-statistics']) {
  await copyFile(resolve(root, `examples/${name}/manifest.json`), resolve(destination, `examples/${name}/manifest.json`));
}
