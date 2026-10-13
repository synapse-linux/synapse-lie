#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare saved IQ2 activation-fragment binaries without GPU/model access."""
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

LLVM = Path('/opt/rocm/llvm/bin')


def command(*argv):
    return subprocess.check_output([str(x) for x in argv], text=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def symbol_asm(scratch, symbol):
    for image in sorted(scratch.glob('synapse-lie-bench.*.hipv4-*')):
        if symbol not in command(LLVM / 'llvm-nm', '--defined-only', image):
            continue
        output = command(LLVM / 'llvm-objdump', '-d',
                         '--disassemble-symbols=' + symbol, image)
        lines = [line.split('//')[0].strip() for line in output.splitlines()
                 if line[:1].isspace() and line.split('//')[0].strip()]
        if not lines:
            raise ValueError(f'No instructions for {symbol}')
        return lines
    raise ValueError(f'Device symbol not found: {symbol}')


def normalize_pc_literals(lines):
    result = []
    for line in lines:
        if (result and result[-1].startswith('s_getpc_b64 ') and
                line.startswith('s_add_u32 ') and
                re.search(r'0xfffe[0-9a-f]+$', line)):
            line = re.sub(r'0xfffe[0-9a-f]+$', '<pc-relative-literal>', line)
        result.append(line)
    return result


def inspect(binary, scratch, target_shape):
    copy = scratch / binary.name
    shutil.copyfile(binary, copy)
    command(LLVM / 'llvm-objdump', '--offloading', copy)
    symbols, routed = {}, []
    for image in sorted(scratch.glob(copy.name + '.*.hipv4-*')):
        notes = command(LLVM / 'llvm-readelf', '--notes', image)
        with image.open('rb') as stream:
            elf = ELFFile(stream)
            for sym in elf.get_section_by_name('.symtab').iter_symbols():
                if (sym['st_info']['type'] != 'STT_FUNC' or not sym['st_size'] or
                        not isinstance(sym['st_shndx'], int)):
                    continue
                section = elf.get_section(sym['st_shndx'])
                offset = sym['st_value'] - section['sh_addr']
                body = section.data()[offset:offset + sym['st_size']]
                symbols.setdefault(sym.name, set()).add(digest(body))
                if not sym.name.startswith('_ZN17glm53_qwen_routed19RoutedF16GEMMKernel'):
                    continue
                name = command(LLVM / 'llvm-cxxfilt', sym.name).strip()
                if f', {target_shape[0]}, {target_shape[1]}, 2, true,' not in name:
                    continue
                block = next(part for part in re.split(r'(?=^  - \.args:)', notes, flags=re.M)
                             if f'.name:           {sym.name}' in part)
                fields = ('group_segment_fixed_size', 'private_segment_fixed_size',
                          'sgpr_count', 'vgpr_count', 'sgpr_spill_count', 'vgpr_spill_count')
                resources = {key: int(re.search(r'^    \.' + key + r':\s+(\d+)', block, re.M)[1])
                             for key in fields}
                asm = command(LLVM / 'llvm-objdump', '-d', '--disassemble-symbols=' + sym.name, image)
                counts = Counter(re.findall(r'^\s*([a-z][a-z0-9_]+)\s', asm, re.M))
                selected = {key: count for key, count in sorted(counts.items())
                            if any(word in key for word in ('wmma', 'waitcnt', 'barrier', 'ds_', 'scratch'))}
                routed.append({'symbol': sym.name, 'demangled': name, 'bytes': len(body),
                               'sha256': digest(body), 'resources': resources,
                               'static_opcodes': selected})
    if len(routed) != 1:
        raise ValueError(f'Expected one IQ2 paired BM{target_shape[0]}/BN{target_shape[1]} kernel, found {len(routed)}')
    return {'binary_sha256': digest(binary.read_bytes()), 'target_kernel': routed[0],
            'device_function_hashes': {k: sorted(v) for k, v in symbols.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--target-shape', choices=('256,64', '128,128'), default='256,64')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='device-pair-', dir=args.output.parent) as tmp:
        root = Path(tmp)
        for arm in ('control', 'candidate'):
            (root / arm).mkdir()
        target_shape = tuple(map(int, args.target_shape.split(',')))
        control = inspect(args.control, root / 'control', target_shape)
        candidate = inspect(args.candidate, root / 'candidate', target_shape)
        keys = set(control['device_function_hashes']) | set(candidate['device_function_hashes'])
        differences = sorted(key for key in keys if control['device_function_hashes'].get(key) !=
                             candidate['device_function_hashes'].get(key))
        target = control['target_kernel']['symbol']
        non_target = {}
        for key in differences:
            if key == target:
                continue
            if (key not in control['device_function_hashes'] or
                    key not in candidate['device_function_hashes']):
                non_target[key] = {
                    'control_present': key in control['device_function_hashes'],
                    'candidate_present': key in candidate['device_function_hashes'],
                }
                continue
            before = symbol_asm(root / 'control', key)
            after = symbol_asm(root / 'candidate', key)
            non_target[key] = {
                'raw_instruction_lines_differ': before != after,
                'equal_after_pc_relative_literal_normalization':
                    normalize_pc_literals(before) == normalize_pc_literals(after),
            }
    result = {'SPDX-License-Identifier': 'MIT', 'gpu_run': False, 'model_opened': False,
              'control': control, 'candidate': candidate, 'different_device_symbols': differences,
              'non_target_device_symbols': non_target,
              'interpretation': 'Static code/resource evidence only; runtime dispatch and speed require original-model measurements.'}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'different_symbols': len(differences),
                      'control_kernel': control['target_kernel'],
                      'candidate_kernel': candidate['target_kernel']}, indent=2))


if __name__ == '__main__':
    main()
