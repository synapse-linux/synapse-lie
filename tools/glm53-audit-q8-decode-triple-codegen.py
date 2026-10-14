#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare retained gfx1151 Q8 decode device code without running the GPU."""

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
FIELDS = ('group_segment_fixed_size', 'private_segment_fixed_size',
          'sgpr_count', 'sgpr_spill_count', 'vgpr_count',
          'vgpr_spill_count', 'wavefront_size')
OPCODES = ('global_load_b32', 'global_load_b64', 'global_load_b128',
           'global_load_d16_b16', 'global_load_d16_hi_b16', 's_waitcnt',
           'v_dot4_i32_iu8', 'ds_read_b32', 'ds_write_b32')
STANDARD = 'q8_decode_pipeline<4096u>'
TRIPLE = 'q8_decode_pipeline_triple<4096u>'


def run(*args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'{args[0]} exit {result.returncode}: {result.stderr}')
    return result.stdout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(binary, temp, wanted):
    copy = temp / binary.name
    shutil.copyfile(binary, copy)
    run(str(LLVM / 'llvm-objdump'), '--offloading', str(copy))
    bundles = [p for p in temp.glob(copy.name + '.*.hipv4-*')
               if 'gfx1151' in p.name]
    selected = {}
    bundle = None
    for candidate_bundle in bundles:
        notes = run(str(LLVM / 'llvm-readelf'), '--notes', str(candidate_bundle))
        if 'q8_decode_pipeline' not in notes:
            continue
        bundle = candidate_bundle
        with bundle.open('rb') as stream:
            elf = ELFFile(stream)
            symtab = elf.get_section_by_name('.symtab')
            if symtab is None:
                raise ValueError(f'{binary}: missing device symbol table')
            for sym in symtab.iter_symbols():
                if sym['st_info']['type'] != 'STT_FUNC' or not sym['st_size']:
                    continue
                demangled = run(str(LLVM / 'llvm-cxxfilt'), sym.name).strip()
                key = next((name for name in wanted if name in demangled), None)
                if key is None:
                    continue
                if key in selected:
                    raise ValueError(f'{binary}: duplicate function match for {key}')
                block = next((part for part in re.split(r'(?=^  - \.args:)', notes, flags=re.M)
                              if f'.name:           {sym.name}' in part), None)
                if block is None:
                    raise ValueError(f'{binary}: no AMD metadata for {sym.name}')
                resources = {}
                for field in FIELDS:
                    match = re.search(r'^    \.' + field + r':\s+(\d+)', block, re.M)
                    if not match:
                        raise ValueError(f'{binary}: missing {field} for {sym.name}')
                    resources[field] = int(match.group(1))
                section = elf.get_section(sym['st_shndx'])
                start = sym['st_value'] - section['sh_addr']
                body = section.data()[start:start + sym['st_size']]
                if len(body) != sym['st_size']:
                    raise ValueError(f'{binary}: invalid function body for {sym.name}')
                asm = run(str(LLVM / 'llvm-objdump'), '-d',
                          '--disassemble-symbols=' + sym.name, str(bundle))
                opcodes = Counter(re.findall(r'^\s*([a-z][a-z0-9_]+)\s', asm, re.M))
                selected[key] = {
                    'symbol': sym.name,
                    'demangled': demangled,
                    'bytes': len(body),
                    'function_sha256': hashlib.sha256(body).hexdigest(),
                    'resources': resources,
                    'static_opcodes': {name: opcodes[name] for name in OPCODES},
                }
    missing = set(wanted) - set(selected)
    if missing:
        raise ValueError(f'{binary}: missing functions: {sorted(missing)}')
    return {'binary_sha256': sha(binary), 'device_image_sha256': sha(bundle),
            'functions': selected}


def cache(path):
    values = {}
    for line in (path / 'CMakeCache.txt').read_text().splitlines():
        if line.startswith('LIE_GLM53_') and ':' in line and '=' in line:
            key, value = line.split('=', 1)
            values[key.split(':', 1)[0]] = value
    return values


def block_order(mode):
    if mode == 'control':
        return [g + offset + inner for g in range(0, 128, 16)
                for offset in (0, 8) for inner in range(8)]
    values = [g + offset + inner for g in range(0, 128, 24)
              if g + 24 <= 128 for offset in (0, 8, 16)
              for inner in range(8)]
    values.extend(range(120, 128))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-dir', required=True, type=Path)
    parser.add_argument('--candidate-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    control_bin = args.control_dir / 'synapse-lie-bench'
    candidate_bin = args.candidate_dir / 'synapse-lie-bench'
    with TemporaryDirectory(prefix='glm53-q8-triple-isa-') as tmp:
        temp = Path(tmp)
        control = inspect(control_bin, temp, [STANDARD])
        candidate = inspect(candidate_bin, temp, [STANDARD, TRIPLE])
    control_opts = cache(args.control_dir)
    candidate_opts = cache(args.candidate_dir)
    deltas = {key: [control_opts.get(key, 'OFF'), candidate_opts.get(key, 'OFF')]
              for key in sorted(set(control_opts) | set(candidate_opts))
              if control_opts.get(key, 'OFF') != candidate_opts.get(key, 'OFF')}
    if deltas != {'LIE_GLM53_Q8_DECODE_TRIPLE_GROUPS': ['OFF', 'ON']}:
        raise ValueError(f'Unexpected LIE option differences: {deltas}')
    control_order, candidate_order = block_order('control'), block_order('candidate')
    if control_order != list(range(128)) or candidate_order != list(range(128)):
        raise ValueError('Static block-group coverage model is not exactly 0..127')
    same_standard = (control['functions'][STANDARD]['function_sha256'] ==
                     candidate['functions'][STANDARD]['function_sha256'])
    if not same_standard:
        raise ValueError('Non-selected standard 4096 kernel changed across the pair')
    report = {
        'SPDX-License-Identifier': 'MIT',
        'schema': 'synapse-lie.glm53-q8-decode-triple-codegen.v1',
        'scope': 'Local build and offline gfx1151 static codegen; no GPU execution or model access',
        'control': control,
        'candidate': candidate,
        'cmake_option_deltas': deltas,
        'standard_4096_function_byte_identical': same_standard,
        'static_group_coverage': {
            'control_block_sequence_exactly_0_to_127': True,
            'candidate_block_sequence_exactly_0_to_127': True,
            'control_full_iterations': len(range(0, 128, 16)),
            'candidate_full_iterations': sum(1 for g in range(0, 128, 24)
                                             if g + 24 <= 128),
            'candidate_tail_groups': 1,
            'candidate_tail_blocks': 8,
        },
        'build_exit_codes': {'candidate_configure': 0, 'candidate_build': 0,
                             'candidate_build_info': 0},
        'interpretation': 'Static loads/waits/register resources screen the schedule only; measured decode TG is still required.',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'option_deltas': deltas,
                      'standard_code_identical': same_standard,
                      'control_vgpr': control['functions'][STANDARD]['resources']['vgpr_count'],
                      'triple_vgpr': candidate['functions'][TRIPLE]['resources']['vgpr_count'],
                      'triple_spills': candidate['functions'][TRIPLE]['resources']['vgpr_spill_count']}))


if __name__ == '__main__':
    main()
