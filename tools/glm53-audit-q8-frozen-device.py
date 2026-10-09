#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit Q8 instructions in retained gfx1151 GLM benchmark executables offline."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from elftools.elf.elffile import ELFFile


OBJDUMP = '/opt/rocm/llvm/bin/llvm-objdump'
Q8_VECTOR = 'mul_mat_vec_q_moeILNS_9ggml_typeE8ELi1ELb0'
Q8_MATRIX = 'W8A8BlockedWmmaGEMMKernel'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def function_report(bundle, symbol, elf):
    section = elf.get_section(symbol['st_shndx'])
    start = symbol['st_value'] - section['sh_addr']
    body = section.data()[start:start + symbol['st_size']]
    if len(body) != symbol['st_size']:
        raise ValueError(f'Invalid function extent: {symbol.name}')
    command = [OBJDUMP, '--no-show-raw-insn',
               '--disassemble-symbols=' + symbol.name, str(bundle)]
    disassembly = subprocess.run(command, capture_output=True, text=True)
    if disassembly.returncode:
        raise RuntimeError(f'Disassembly failed ({disassembly.returncode}): '
                           + disassembly.stderr)
    lines = disassembly.stdout.splitlines()
    opcodes = Counter(re.findall(r'^\t([a-z][a-z0-9_]*)\s', disassembly.stdout, re.M))
    selected = {name: count for name, count in sorted(opcodes.items())
                if 'dot' in name or 'wmma' in name or name.startswith('global_load')}
    dot_lines = [line.split(' // ', 1)[0].strip() for line in lines
                 if re.match(r'^\tv_dot4_', line)]
    return {'symbol': symbol.name, 'bytes': len(body), 'sha256': digest(body),
            'selected_static_opcodes': selected, 'dot4_instructions': dot_lines,
            'disassembly_exit_code': disassembly.returncode}


def inspect(binary, expected_hash, scratch):
    actual_hash = digest(binary.read_bytes())
    if actual_hash != expected_hash:
        raise ValueError(f'Frozen executable SHA mismatch: {binary}')
    copy = scratch / binary.name
    shutil.copyfile(binary, copy)
    extraction = subprocess.run([OBJDUMP, '--offloading', str(copy)],
                                capture_output=True, text=True)
    if extraction.returncode:
        raise RuntimeError(f'Offload extraction failed ({extraction.returncode}): '
                           + extraction.stderr)
    selected = []
    for bundle in sorted(scratch.glob(binary.name + '.*.hipv4-*')):
        with bundle.open('rb') as stream:
            elf = ELFFile(stream)
            symbols = elf.get_section_by_name('.symtab')
            for symbol in symbols.iter_symbols():
                if (symbol['st_info']['type'] != 'STT_FUNC' or
                        not symbol['st_size'] or
                        not isinstance(symbol['st_shndx'], int)):
                    continue
                if Q8_VECTOR in symbol.name or Q8_MATRIX in symbol.name:
                    result = function_report(bundle, symbol, elf)
                    result['bundle'] = bundle.name.split('.')[1]
                    result['bundle_sha256'] = digest(bundle.read_bytes())
                    selected.append(result)
    vector = [entry for entry in selected if Q8_VECTOR in entry['symbol']]
    matrix = [entry for entry in selected if Q8_MATRIX in entry['symbol']]
    if len(vector) != 1 or len(matrix) != 3:
        raise ValueError(f'Expected 1 Q8 vector and 3 Q8 WMMA bodies; '
                         f'found {len(vector)} and {len(matrix)} in {binary}')
    return {'executable_sha256': actual_hash,
            'offload_extraction_exit_code': extraction.returncode,
            'functions': sorted(selected, key=lambda entry: entry['symbol'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--binary-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    names = ('saved-index-control', 'lossless-imports', 'lossless-head64')
    if any(name not in plan['files'] for name in names):
        raise ValueError('Frozen plan lacks an expected executable hash')
    arms = {}
    with TemporaryDirectory(prefix='glm53-q8-isa-') as directory:
        for name in names:
            arms[name] = inspect(args.binary_dir / name, plan['files'][name],
                                 Path(directory))
    control = {entry['symbol']: entry for entry in arms[names[0]]['functions']}
    byte_exact = all(
        {entry['symbol']: entry['sha256'] for entry in arms[name]['functions']}
        == {symbol: entry['sha256'] for symbol, entry in control.items()}
        for name in names[1:])
    report = {
        'schema': 'synapse-lie.glm53-q8-frozen-device-audit.v1',
        'source_plan_sha256': digest(args.plan.read_bytes()),
        'benchmark_contract': '16K physical IDs / chunk 2048 / TG128 / C1',
        'arms': arms,
        'all_selected_q8_functions_byte_exact_across_arms': byte_exact,
        'gpu_run': False,
        'model_read': False,
        'limits': [
            'Static instruction counts are not dynamic execution counts.',
            'Embedded device instructions do not alone prove runtime dispatch.',
            'Function identity does not attribute benchmark timing or establish repeatability.',
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'byte_exact': byte_exact, 'function_count': len(control),
                      'arms': len(arms), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
