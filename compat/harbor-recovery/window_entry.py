# SPDX-License-Identifier: MIT
"""Private bin/harbor entry for a frozen, separately admitted Mini window."""
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent.parent
    plan = json.loads((root / 'manifest.json').read_text())
    launcher = root / 'harbor-launch.py'
    patch_manifest = root / 'harbor-patch-manifest.json'
    for path in (launcher, patch_manifest):
        row = plan['inputs'][path.name]
        data = path.read_bytes()
        if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
            raise RuntimeError('Frozen Harbor input changed: ' + path.name)
    if json.loads(patch_manifest.read_text()) != plan['harbor_patch_manifest']:
        raise RuntimeError('Frozen Harbor patch manifest differs from window')
    python = plan['harbor_python']
    argv = [python, '-B', str(launcher), '--python', python,
            '--shadow', plan['harbor_shadow_root'], '--entry', plan['harbor_executable'],
            '--manifest', str(patch_manifest)]
    if sys.argv[1:] == ['--lie-verify-private']:
        argv.append('--verify-only')
    else:
        argv.extend(['--', *sys.argv[1:]])
    os.execve(python, argv, dict(os.environ))


if __name__ == '__main__':
    main()
