#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Materialize selected, hash-bound Qwen numerical sources; never run a GPU."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = Path('src/models/qwen38_flash_next/kernels/rocm/mmq')
DEST = ROOT / '.deps/glm53-qwen-quant-kernels-v2'


def digest(data):
    return hashlib.sha256(data).hexdigest()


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
                data = origin.read_bytes()
                if digest(data) != item['source_sha256']:
                    raise ValueError(f'Extraction source differs: {name}')
                lines = data.splitlines(keepends=True)
                data = b''.join(lines[item['first_line'] - 1:item.get('last_line')])
            else:
                data = (base / ('LICENSE' if name == 'LICENSE' else PREFIX / name)).read_bytes()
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
