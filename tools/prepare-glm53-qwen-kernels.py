#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Materialize selected, hash-bound Qwen numerical sources; never run a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = Path('src/models/qwen38_flash_next/kernels/rocm/mmq')
DEST = ROOT / '.deps/glm53-qwen-quant-kernels-v2'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def apply_owned_overlay(name, data, receipt):
    overlay = receipt['owned_overlays'].get(name)
    if overlay is None:
        return data
    if digest(data) != overlay['upstream_sha256']:
        raise ValueError(f'Pinned upstream source differs: {name}')
    patch = ROOT / overlay['patch']
    if digest(patch.read_bytes()) != overlay['patch_sha256']:
        raise ValueError(f'Owned patch differs: {name}')
    with tempfile.TemporaryDirectory(prefix='lie-glm53-qwen-') as directory:
        source = Path(directory) / overlay['source_name']
        source.write_bytes(data)
        result = subprocess.run(
            ['patch', '--batch', '--fuzz=0', '--no-backup-if-mismatch',
             '-p0', '-i', str(patch)], cwd=directory,
            capture_output=True, text=True, check=False)
        if result.returncode:
            raise ValueError(f'Owned patch rejected: {name}: {result.stderr}')
        data = source.read_bytes()
    if digest(data) != overlay['owned_sha256']:
        raise ValueError(f'Owned source differs: {name}: {digest(data)}')
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', nargs='?', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    receipt = json.loads((ROOT / 'config/glm53-qwen-quant-port.json').read_text())
    expected = receipt['files']
    if args.verify:
        for name, checksum in expected.items():
            if digest((DEST / name).read_bytes()) != checksum:
                raise ValueError(f'Selected source differs: {name}')
    else:
        if args.source is None:
            parser.error('source is required without --verify')
        base = args.source.resolve()
        if not base.is_relative_to(ROOT.parents[1]):
            raise ValueError('Source must be the independently fetched source in owned LIE')
        if DEST.exists():
            raise FileExistsError('Destination exists; preserve it and use --verify')
        selected = {}
        # Verify every byte before creating the destination.
        for name, checksum in expected.items():
            if name in receipt['extracts']:
                item = receipt['extracts'][name]
                origin = ROOT / item['source'] if name == 'down_rows4.inc' else base / item['source']
                data = apply_owned_overlay(name, origin.read_bytes(), receipt)
                if digest(data) != item['source_sha256']:
                    raise ValueError(f'Extraction source differs: {name}')
                lines = data.splitlines(keepends=True)
                data = b''.join(lines[item['first_line'] - 1:item.get('last_line')])
            else:
                data = (base / ('LICENSE' if name == 'LICENSE' else PREFIX / name)).read_bytes()
                data = apply_owned_overlay(name, data, receipt)
            if digest(data) != checksum:
                raise ValueError(f'Selected source differs: {name}')
            selected[name] = data
        DEST.mkdir(parents=True)
        for name, data in selected.items():
            target = DEST / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as output:
                output.write(data)
    print(json.dumps({'files_verified': len(expected), 'gpu_access': False,
                      'model_forward': False, 'performance_qualification': False}))


if __name__ == '__main__':
    main()
