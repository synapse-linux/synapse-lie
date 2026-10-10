#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Import every tracked recipe/engine file and apply only its default patch."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import subprocess

ENGINE_URL = 'https://github.com/ashhart/TensorFold.git'
ENGINE_PIN = '17c73e189f5e6a5304cda7ea37f086f9c49b4788'
RECIPE_URL = 'https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold.git'
RECIPE_PIN = '4c0dea8ebe93a1d445d6a716b5a38995ff6e9362'
DEFAULT_PATCH = 'patches/0002-flash-next-v061.patch'


def copy_checkout(source, destination, url, pin):
    source = source.resolve(strict=True)
    def git(*args):
        return subprocess.check_output(['git', '-C', str(source), *args])
    if git('remote', 'get-url', 'origin').decode().strip() != url:
        raise ValueError('Unexpected upstream repository')
    if git('rev-parse', 'HEAD').decode().strip() != pin:
        raise ValueError('Unexpected upstream revision')
    if git('status', '--porcelain', '--untracked-files=all').strip():
        raise ValueError('Upstream checkout must be clean')
    if destination.exists() or destination.is_symlink():
        raise ValueError('Import destination already exists')
    entries = []
    for record in git('ls-tree', '-r', '-z', '--full-tree', 'HEAD').split(b'\0'):
        if not record:
            continue
        metadata, name = record.split(b'\t', 1)
        mode, kind, oid = metadata.decode().split()
        name = name.decode('utf-8', errors='strict')
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or '.git' in path.parts:
            raise ValueError('Invalid upstream path')
        if kind != 'blob' or mode not in ('100644', '100755'):
            raise ValueError('Unsupported upstream entry: ' + name)
        entries.append((name, mode, oid))
    if not entries or any(name == 'manifest.json' for name, _, _ in entries):
        raise ValueError('Unexpected upstream inventory')
    destination.mkdir(parents=True)
    files = {}
    for name, mode, oid in entries:
        original = source / name
        if original.is_symlink() or not original.resolve(strict=True).is_relative_to(source):
            raise ValueError('Upstream file escaped checkout: ' + name)
        raw = original.read_bytes()
        blob = b'blob ' + str(len(raw)).encode('ascii') + b'\0' + raw
        if hashlib.sha1(blob).hexdigest() != oid:
            raise ValueError('Upstream blob mismatch: ' + name)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as f:
            f.write(raw)
        target.chmod(0o755 if mode == '100755' else 0o644)
        if target.read_bytes() != raw:
            raise ValueError('Imported bytes mismatch: ' + name)
        files[name] = {'sha256': hashlib.sha256(raw).hexdigest(), 'git_blob': oid,
                       'git_mode': mode, 'bytes': len(raw)}
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--recipe', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--recipe-output', type=Path, required=True)
    a = p.parse_args()
    out, recipe_out = a.output.absolute(), a.recipe_output.absolute()
    recipe_files = copy_checkout(a.recipe, recipe_out, RECIPE_URL, RECIPE_PIN)
    recipe_manifest = {'schema': 'synapse-lie.complete-recipe.v1', 'repository': RECIPE_URL,
                       'recipe_pin': RECIPE_PIN, 'source_license': 'MIT; original notices retained',
                       'scope': 'Every tracked upstream file, byte-for-byte',
                       'files': recipe_files, 'upstream_scripts_executed': False}
    (recipe_out / 'manifest.json').write_text(json.dumps(recipe_manifest, indent=2) + '\n')
    base = copy_checkout(a.upstream, out, ENGINE_URL, ENGINE_PIN)
    defaults = sorted(name for name in recipe_files
                      if name.startswith('patches/') and name.endswith('.patch') and name.count('/') == 1)
    if defaults != [DEFAULT_PATCH]:
        raise ValueError('Unexpected default recipe patch order')
    patch_bytes = (recipe_out / DEFAULT_PATCH).read_bytes()
    result = subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p0', '-d', str(out / 'src')],
                            input=patch_bytes, capture_output=True)
    patches = [{'path': DEFAULT_PATCH, 'sha256': hashlib.sha256(patch_bytes).hexdigest(),
                'exit_code': result.returncode, 'stdout': result.stdout.decode(),
                'stderr': result.stderr.decode()}]
    if result.returncode:
        (out / 'import-failure.json').write_text(json.dumps(patches, indent=2) + '\n')
        raise SystemExit(result.returncode)
    final = {str(f.relative_to(out)): hashlib.sha256(f.read_bytes()).hexdigest()
             for f in sorted(out.rglob('*')) if f.is_file()}
    manifest = {'schema': 'synapse-lie.complete-tensorfold.v1', 'repository': ENGINE_URL,
                'source_pin': ENGINE_PIN, 'recipe_pin': RECIPE_PIN,
                'source_license': 'Apache-2.0 with retained MIT and third-party notices; see LICENSE, NOTICE, LICENSES',
                'recipe_license': 'MIT', 'scope': 'Every tracked engine file; only the complete default official recipe patch applied',
                'upstream_files': base, 'patches': patches, 'files': final,
                'first_party_numerical_changes': False, 'default_recipe_profile': True,
                'optional_language_patch_applied': False}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'source_pin': ENGINE_PIN, 'recipe_pin': RECIPE_PIN,
                      'engine_upstream_files': len(base), 'engine_final_files': len(final),
                      'recipe_files': len(recipe_files), 'patches': len(patches),
                      'first_party_numerical_changes': False}))


if __name__ == '__main__':
    main()
