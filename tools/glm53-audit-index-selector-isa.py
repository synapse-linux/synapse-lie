#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Inspect frozen GLM top-512 GPU resource metadata without running a GPU."""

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
FIELDS = ('group_segment_fixed_size', 'private_segment_fixed_size',
          'sgpr_count', 'sgpr_spill_count', 'vgpr_count', 'vgpr_spill_count',
          'wavefront_size')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def metadata(bundle):
    command = [str(LLVM / 'llvm-readelf'), '--notes', str(bundle)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'llvm-readelf exit {result.returncode}: {result.stderr}')
    entries = {}
    for block in re.split(r'(?=^  - \.args:)', result.stdout, flags=re.M):
        name = re.search(r'^    \.name:\s+(\S+)', block, re.M)
        if not name or 'partial_topkILj' not in name.group(1):
            continue
        values = {}
        for field in FIELDS:
            found = re.search(r'^    \.' + field + r':\s+(\d+)', block, re.M)
            if not found:
                raise ValueError(f'Missing {field} for {name.group(1)}')
            values[field] = int(found.group(1))
        entries[name.group(1)] = values
    return entries, result.returncode


def functions(bundle, meta):
    entries = []
    with bundle.open('rb') as stream:
        elf = ELFFile(stream)
        for symbol in elf.get_section_by_name('.symtab').iter_symbols():
            if (symbol['st_info']['type'] != 'STT_FUNC' or
                    not symbol['st_size'] or 'partial_topkILj' not in symbol.name):
                continue
            geometry = re.search(r'partial_topkILj(\d+)ELj(\d+)ELb([01])ELb([01])',
                                 symbol.name)
            if not geometry or symbol.name not in meta:
                raise ValueError('Unexpected selector symbol: ' + symbol.name)
            section = elf.get_section(symbol['st_shndx'])
            offset = symbol['st_value'] - section['sh_addr']
            body = section.data()[offset:offset + symbol['st_size']]
            if len(body) != symbol['st_size']:
                raise ValueError('Invalid function extent: ' + symbol.name)
            entries.append({
                'max_pools_template': int(geometry.group(1)),
                'threads': int(geometry.group(2)),
                'resident': bool(int(geometry.group(3))),
                'preview': bool(int(geometry.group(4))),
                'function_bytes': len(body), 'function_sha256': sha(body),
                'resources': meta[symbol.name],
            })
    if len(entries) != 8:
        raise ValueError(f'Expected eight selector functions, got {len(entries)}')
    return sorted(entries, key=lambda item: (item['max_pools_template'],
                                             item['preview']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    expected = plan['files'][args.binary.name]
    if sha(args.binary.read_bytes()) != expected:
        raise ValueError('Frozen executable SHA mismatch')
    with TemporaryDirectory(prefix='glm53-selector-isa-') as directory:
        copy = Path(directory) / args.binary.name
        shutil.copyfile(args.binary, copy)
        extraction = subprocess.run([str(LLVM / 'llvm-objdump'), '--offloading',
                                     str(copy)], capture_output=True, text=True)
        if extraction.returncode:
            raise RuntimeError(f'Offload extraction exit {extraction.returncode}: '
                               + extraction.stderr)
        bundle = next(Path(directory).glob(copy.name + '.0.hipv4-*'))
        meta, notes_exit = metadata(bundle)
        entries = functions(bundle, meta)
        bundle_hash = sha(bundle.read_bytes())
    sources = [Path('src/models/glm53/index_plan.c'),
               Path('src/models/glm53/index_select_batch.hip.inc')]
    report = {
        'schema': 'synapse-lie.glm53-index-selector-frozen157-isa.v1',
        'scope': 'Offline frozen gfx1151 device-image selector resource screen; no GPU/model run',
        'source_plan_sha256': sha(args.plan.read_bytes()),
        'source_binary_sha256': expected,
        'device_bundle0_sha256': bundle_hash,
        'sources_sha256': {str(path): sha(path.read_bytes()) for path in sources},
        'tool': 'llvm-objdump --offloading, llvm-readelf --notes, pyelftools ELF function extraction',
        'command_exit_codes': {'offloading': extraction.returncode,
                               'notes': notes_exit},
        'functions': entries,
        'limits': [
            'Static register and LDS counts do not establish occupancy or latency.',
            'No original-model 128K selector timing or actual radix-digit count is available.',
            'At most 32768 pooled rows the runtime dispatch is resident; above it the runtime dispatch is streaming.',
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'functions': len(entries), 'offloading_exit': extraction.returncode,
                      'notes_exit': notes_exit, 'output': str(args.output)}))


if __name__ == '__main__':
    main()
