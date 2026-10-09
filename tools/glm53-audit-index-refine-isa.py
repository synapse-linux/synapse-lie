#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Inspect the compiled gfx1151 exact-index refinement kernel without a GPU."""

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
SYMBOL = '_ZL19index_refine_scoresPfPK6__halfPKfS4_S4_jj'
RESOURCES = ('group_segment_fixed_size', 'private_segment_fixed_size',
             'sgpr_count', 'sgpr_spill_count', 'vgpr_count',
             'vgpr_spill_count', 'wavefront_size')
OPCODES = ('global_load_b32', 'global_load_d16_b16',
           'global_load_d16_hi_b16', 'ds_bpermute_b32',
           'v_add_f32_e32', 'v_add_f32_dpp', 'v_mov_b32_dpp',
           'v_dual_mul_f32', 'v_dual_add_f32')


def run(*arguments):
    result = subprocess.run(arguments, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'{arguments[0]} exit {result.returncode}: {result.stderr}')
    return result.stdout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(binary):
    with TemporaryDirectory(prefix='glm53-index-refine-isa-') as directory:
        copy = Path(directory) / binary.name
        shutil.copyfile(binary, copy)
        run(str(LLVM / 'llvm-objdump'), '--offloading', str(copy))
        matches = []
        for bundle in Path(directory).glob(copy.name + '.*.hipv4-*'):
            if 'gfx1151' not in bundle.name:
                continue
            notes = run(str(LLVM / 'llvm-readelf'), '--notes', str(bundle))
            for block in re.split(r'(?=^  - \.args:)', notes, flags=re.M):
                if f'.name:           {SYMBOL}' in block:
                    matches.append((bundle, block))
        if len(matches) != 1:
            raise ValueError('Expected exactly one gfx1151 refinement metadata record')
        bundle, metadata = matches[0]
        fields = {}
        for name in RESOURCES:
            found = re.search(r'^    \.' + name + r':\s+(\d+)', metadata, re.M)
            if not found:
                raise ValueError('Missing kernel resource: ' + name)
            fields[name] = int(found.group(1))
        asm = run(str(LLVM / 'llvm-objdump'), '-d',
                  '--disassemble-symbols=' + SYMBOL, str(bundle))
        opcodes = re.findall(r'^\s*([a-z][a-z0-9_]+)\s', asm, re.M)
        if not opcodes:
            raise ValueError('Empty refinement disassembly')
        counts = {name: opcodes.count(name) for name in OPCODES}
        dpp_shifts = {str(offset): len(re.findall(r'\brow_shl:' + str(offset) + r'\b', asm))
                      for offset in (1, 2, 4, 8)}
        with bundle.open('rb') as stream:
            elf = ELFFile(stream)
            symtab = elf.get_section_by_name('.symtab')
            if symtab is None:
                raise ValueError('Missing device symbol table')
            symbols = [symbol for symbol in symtab.iter_symbols()
                       if symbol.name == SYMBOL and symbol['st_size']]
            if len(symbols) != 1:
                raise ValueError('Expected exactly one refinement function symbol')
            symbol = symbols[0]
            section = elf.get_section(symbol['st_shndx'])
            offset = symbol['st_value'] - section['sh_addr']
            body = section.data()[offset:offset + symbol['st_size']]
            if len(body) != symbol['st_size']:
                raise ValueError('Invalid refinement function extent')
        return {
            'device_image_sha256': sha(bundle),
            'device_bundle_index': int(re.search(r'\.(\d+)\.hipv4-', bundle.name).group(1)),
            'refinement_function_bytes': len(body),
            'refinement_function_sha256': hashlib.sha256(body).hexdigest(),
            'resources': fields,
            'static_instruction_counts': counts,
            'dpp_row_shift_controls': dpp_shifts,
            'static_instructions_total': len(opcodes),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--expected-sha256')
    args = parser.parse_args()
    binary_hash = sha(args.binary)
    if args.expected_sha256 and binary_hash != args.expected_sha256:
        raise ValueError('Frozen binary SHA256 mismatch')
    report = {
        'schema': 'synapse-lie.glm53-index-refine-isa.v1',
        'SPDX-License-Identifier': 'MIT',
        'scope': 'Offline resource and static-instruction screen of one retained gfx1151 HIP executable, not a GPU run',
        'binary': str(args.binary),
        'binary_sha256': binary_hash,
        'source': str(SOURCE),
        'source_sha256': sha(SOURCE),
        'kernel_symbol': SYMBOL,
        **inspect(args.binary),
        'limits': [
            'Static instruction counts are not dynamic executions, memory transactions or GPU time.',
            'A loop body can execute many times for each passing row and model head.',
            'Register metadata does not establish achieved occupancy or elapsed time.',
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'vgpr': report['resources']['vgpr_count'],
                      'vgpr_spills': report['resources']['vgpr_spill_count'],
                      'ds_bpermute_b32': report['static_instruction_counts']['ds_bpermute_b32']}))


if __name__ == '__main__':
    main()
