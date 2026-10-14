#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Materialize exact selected Qwen matrix kernels; no build, model or GPU access."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', nargs='?', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    receipt = json.loads((ROOT / 'config/glm53-qwen-mmq-port.json').read_text())
    dest = ROOT / receipt['destination']
    if args.verify:
        for name, checksum in receipt['files'].items():
            if digest((dest / name).read_bytes()) != checksum:
                raise ValueError(f'Selected source differs: {name}')
    else:
        if args.source is None:
            parser.error('source is required without --verify')
        base = args.source.resolve()
        if not base.is_relative_to(ROOT.parents[1]):
            raise ValueError('Source must be independently fetched inside owned LIE')
        if dest.exists():
            raise FileExistsError('Destination exists; preserve it and use --verify')
        selected = {}
        for name, checksum in receipt['files'].items():
            origin = receipt['origins'][name]
            data = (base / origin['source']).read_bytes()
            if digest(data) != origin['source_sha256']:
                raise ValueError(f'Extraction source differs: {name}')
            if 'first_line' in origin:
                data = b''.join(data.splitlines(keepends=True)[
                    origin['first_line'] - 1:origin['last_line']])
            if digest(data) != checksum:
                raise ValueError(f'Selected bytes differ: {name}')
            selected[name] = data
        dest.mkdir(parents=True)
        for name, data in selected.items():
            with (dest / name).open('xb') as stream:
                stream.write(data)
    print(json.dumps({'files_verified': len(receipt['files']),
                      'gpu_access': False, 'model_forward': False,
                      'performance_qualification': False}))


if __name__ == '__main__':
    main()
