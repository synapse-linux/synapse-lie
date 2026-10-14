#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce selected compact Qwen expert sources without GPU/model access."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def between(text, first, after):
    if text.count(first) != 1 or text.count(after) != 1:
        raise ValueError('Extraction markers differ from the retained source')
    return text[text.index(first):text.index(after)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='?', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    receipt = json.loads((ROOT / 'config/glm53-qwen-routed-port.json').read_text())
    dest = ROOT / receipt['destination']
    if digest((ROOT / receipt['adapted_body']).read_bytes()) != receipt.get(
            'current_owned_body_sha256', receipt['adapted_body_sha256']):
        raise ValueError('Owned Flash adaptation differs from its manifest')
    if args.verify:
        selected = {name: (dest / name).read_bytes() for name in receipt['files']}
    else:
        if args.source is None:
            parser.error('source is required without --verify')
        base = args.source.resolve()
        if not base.is_relative_to(ROOT.parents[1]):
            raise ValueError('Source must be independently fetched inside owned LIE')
        if dest.exists():
            raise FileExistsError('Destination exists; preserve it and use --verify')
        origin = receipt['origins']
        raw = (base / origin['kernel_source']).read_bytes()
        scaled = (base / origin['scaled_source']).read_bytes()
        if digest(raw) != origin['kernel_source_sha256'] or digest(scaled) != origin['scaled_source_sha256']:
            raise ValueError('Extraction source differs from the retained snapshot')
        text = raw.decode()
        body = between(text, 'constexpr std::size_t kRoutedTileTokens = 16;',
                       '/// Compacts the routed assignments by expert with 16-row padded buckets.')
        helpers = between(text, '// F16 WMMA fragments (wave32):',
                          '// Keep indexer queries in F32:')
        block = text[text.index('struct Q8_0Block {'):]
        helpers += block[:block.index('\n', block.index('static_assert(sizeof(Q8_0Block)')) + 1]
        scaled_text = scaled.decode()
        marker = '\nbool PackQ2ScaledRows('
        if scaled_text.count(marker) != 1:
            raise ValueError('Scaled-row extraction marker differs')
        selected = {'routed-original.inc': body.encode(), 'helpers.inc': helpers.encode(),
                    'scaled-rows.inc': (scaled_text.split(marker)[0] + '\n').encode(),
                    'LICENSE': (base / 'LICENSE').read_bytes()}
    for name, checksum in receipt['files'].items():
        if digest(selected[name]) != checksum:
            raise ValueError(f'Selected bytes differ: {name}')
    if not args.verify:
        dest.mkdir(parents=True)
        for name, data in selected.items():
            with (dest / name).open('xb') as out:
                out.write(data)
    print(json.dumps({'files_verified': len(selected), 'gpu_access': False,
                      'model_forward': False, 'performance_qualification': False}))


if __name__ == '__main__':
    main()
