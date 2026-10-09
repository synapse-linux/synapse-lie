# SPDX-License-Identifier: MIT
"""Launch the optional private Harbor patch before Python startup hooks import it."""
import argparse
import hashlib
import json
import os
from pathlib import Path

CHILD = r'''
import hashlib, importlib, importlib.metadata, json, runpy, sys
from pathlib import Path
shadow, manifest_path, entry, verify, *args = sys.argv[1:]
root = Path(shadow)
manifest = json.loads(Path(manifest_path).read_text())
for package in ('harbor', 'litellm'):
    if importlib.metadata.version(package) != manifest[package]:
        raise RuntimeError('Unsupported package version: ' + package)
origins = {}
for name, row in manifest['files'].items():
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != row['after_sha256']:
        raise RuntimeError('Private Harbor patch hash mismatch: ' + name)
    module = importlib.import_module(name[:-3].replace('/', '.'))
    actual = Path(module.__file__).resolve()
    if actual != path.resolve():
        raise RuntimeError('Private Harbor module was bypassed: ' + name + ' -> ' + str(actual))
    origins[name] = str(actual)
if verify == 'yes':
    print(json.dumps({'private_patch_loaded': True, 'origins': origins}))
else:
    sys.argv = [entry, *args]
    runpy.run_path(entry, run_name='__main__')
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--shadow', type=Path, required=True)
    parser.add_argument('--entry', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('manifest.json'))
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    shadow = opts.shadow.resolve(strict=True)
    manifest_path = opts.manifest.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    for name, row in manifest['files'].items():
        if hashlib.sha256((shadow / name).read_bytes()).hexdigest() != row['after_sha256']:
            raise RuntimeError('Private Harbor patch hash mismatch: ' + name)
    env = dict(os.environ)
    prior = env.get('PYTHONPATH')
    env['PYTHONPATH'] = str(shadow) + (os.pathsep + prior if prior else '')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    args = opts.args[1:] if opts.args[:1] == ['--'] else opts.args
    # Keep the venv executable path: resolving its symlink loses venv discovery.
    python = str(opts.python.absolute())
    entry = str(opts.entry.absolute())
    os.execve(python, [python, '-B', '-c', CHILD, str(shadow), str(manifest_path),
                      entry, 'yes' if opts.verify_only else 'no', *args], env)


if __name__ == '__main__':
    main()
