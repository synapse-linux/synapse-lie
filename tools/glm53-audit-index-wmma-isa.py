#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Inspect a compiled gfx1151 WMMA index scorer without executing a GPU."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from elftools.elf.elffile import ELFFile


LLVM = Path('/opt/rocm/llvm/bin')
SOURCE = Path('src/models/glm53/index_scores_wmma.hip.inc')
SYMBOL = '_ZL19index_scores_wmma16PfPK6__halfS2_PKfjjj'


def run(*arguments):
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'{arguments[0]} exit {result.returncode}: {result.stderr}')
    return result.stdout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--expected-sha256')
    args = parser.parse_args()
    binary_hash = sha(args.binary)
    if args.expected_sha256 and binary_hash != args.expected_sha256:
        raise ValueError('Frozen binary SHA256 mismatch')
    with TemporaryDirectory(prefix='glm53-index-wmma-isa-') as directory:
        copy = Path(directory) / args.binary.name
        shutil.copyfile(args.binary, copy)
        run(str(LLVM / 'llvm-objdump'), '--offloading', str(copy))
        bundles = list(Path(directory).glob(copy.name + '.*.hipv4-*'))
        matches = []
        for bundle in bundles:
            if 'gfx1151' not in bundle.name:
                continue
            notes = run(str(LLVM / 'llvm-readelf'), '--notes', str(bundle))
            for block in re.split(r'(?=^  - \.args:)', notes, flags=re.M):
                if f'.name:           {SYMBOL}' in block:
                    matches.append((bundle, block))
        if len(matches) != 1:
            raise ValueError('Expected exactly one scorer metadata record')
        bundle, metadata = matches[0]
        fields = {}
        for name in ('group_segment_fixed_size', 'private_segment_fixed_size',
                     'sgpr_count', 'sgpr_spill_count', 'vgpr_count',
                     'vgpr_spill_count', 'wavefront_size'):
            found = re.search(r'^    \.' + name + r':\s+(\d+)', metadata, re.M)
            if not found:
                raise ValueError('Missing kernel resource: ' + name)
            fields[name] = int(found.group(1))
        asm = run(str(LLVM / 'llvm-objdump'), '-d',
                  '--disassemble-symbols=' + SYMBOL, str(bundle))
        opcodes = re.findall(r'^\s*([a-z][a-z0-9_]+)\s', asm, re.M)
        counts = {name: opcodes.count(name) for name in
                  ('global_load_b128', 'global_load_b32',
                   'v_wmma_f32_16x16x16_f16')}
        if counts['v_wmma_f32_16x16x16_f16'] != 16:
            raise ValueError('Unexpected compiled WMMA inner body')
        bundle_hash = sha(bundle)
        with bundle.open('rb') as stream:
            elf = ELFFile(stream)
            symbols = [symbol for symbol in elf.get_section_by_name('.symtab').iter_symbols()
                       if symbol.name == SYMBOL and symbol['st_size']]
            if len(symbols) != 1:
                raise ValueError('Expected exactly one scorer function symbol')
            symbol = symbols[0]
            section = elf.get_section(symbol['st_shndx'])
            offset = symbol['st_value'] - section['sh_addr']
            body = section.data()[offset:offset + symbol['st_size']]
            if len(body) != symbol['st_size']:
                raise ValueError('Invalid scorer function extent')
            function_hash = hashlib.sha256(body).hexdigest()
    report = {
        'schema': 'synapse-lie.glm53-index-wmma-isa.v1',
        'SPDX-License-Identifier': 'MIT',
        'scope': 'Offline resource and static-instruction screen of one retained gfx1151 HIP executable, not a GPU run',
        'binary': str(args.binary),
        'binary_sha256': binary_hash,
        'device_image_sha256': bundle_hash,
        'device_bundle_index': int(re.search(r'\.(\d+)\.hipv4-', bundle.name).group(1)),
        'scorer_function_bytes': len(body),
        'scorer_function_sha256': function_hash,
        'source': str(SOURCE),
        'source_sha256': sha(SOURCE),
        'kernel_symbol': SYMBOL,
        'resources': fields,
        'static_instruction_counts': counts,
        'limits': [
            'Static instruction counts are not dynamic executions or memory transactions.',
            'The binary hash and kernel function hash identify the inspected image; equal source names alone would not.',
            'Register counts do not establish achieved occupancy or elapsed time.',
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'vgpr': fields['vgpr_count'],
                      'vgpr_spills': fields['vgpr_spill_count'],
                      'global_load_b128': counts['global_load_b128'],
                      'wmma': counts['v_wmma_f32_16x16x16_f16']}))


if __name__ == '__main__':
    main()
