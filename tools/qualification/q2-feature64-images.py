# SPDX-License-Identifier: MIT
"""Static Q2 extraction/candidate ABI and ISA audit. No GPU code loading."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
from amdgpu_function_isa import count_function, function_extent, kernel_descriptor
from hip_codeobjects import codeobject_spans

NATIVE_IMAGE = '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0'
NATIVE_OBJECT = 'be291ca879cffc8b770b0c83888bb29ec3ce9cd054c225c576629e2a028b5c4c'
NATIVE_SYMBOL = '_ZN3lie8qwen_hip6routed25RoutedQ2HalfStorageKernelILNS1_10WeightTypeE10ELi128ELi48ELi2ELb0ELb0ELb1ELb0EEEvPKvPKNSt11conditionalIXaaeqT_LS3_10EntT5_Ef6__halfE4typeEPKiSD_SD_SD_PKfPfPS7_mmS5_'

_INTEGER_FIELDS = (
    '.group_segment_fixed_size', '.kernarg_segment_align', '.kernarg_segment_size',
    '.max_flat_workgroup_size', '.private_segment_fixed_size', '.sgpr_count',
    '.sgpr_spill_count', '.uniform_work_group_size', '.vgpr_count', '.vgpr_spill_count',
    '.wavefront_size', '.workgroup_processor_mode')


def metadata(text, symbol, threads):
    """Narrow, fail-closed reader of the retained LLVM notes representation.

    General YAML acceptance is unnecessary here. Preserve all selected kernel
    lines, including access qualifiers and language data, for full comparison.
    """
    if (type(threads) is not int or threads not in (128, 256) or text.count('amdhsa.kernels:') != 1 or
            re.findall(r'^amdhsa.target:[ \t]*(\S+)[ \t]*$', text, re.M) !=
            ['amdgcn-amd-amdhsa--gfx1151']):
        raise ValueError('Missing or incompatible AMDGPU metadata target')
    chunks = re.split(r'(?m)^  - \.args:[ \t]*$', text[text.index('amdhsa.kernels:'):])[1:]
    names = re.findall(r'^    \.name:[ \t]*(\S+)[ \t]*$', text, re.M)
    if len(names) != len(chunks) or len(set(names)) != len(names):
        raise ValueError('Missing or duplicate kernel metadata name')
    selected = [chunk for chunk in chunks if re.search(
        r'^    \.name:[ \t]*' + re.escape(symbol) + r'[ \t]*$', chunk, re.M)]
    if len(selected) != 1:
        raise ValueError('Missing or ambiguous selected kernel metadata')
    lines = []
    for line in selected[0].splitlines():
        if line and not line.startswith('    '):
            break
        if line:
            lines.append(line.rstrip())
    block = '\n'.join(lines)
    fields = {}
    for key in (*_INTEGER_FIELDS, '.uses_dynamic_stack', '.symbol'):
        values = re.findall(r'^    ' + re.escape(key) + r':[ \t]*(\S+)[ \t]*$', block, re.M)
        if len(values) != 1:
            raise ValueError('Missing or ambiguous metadata field: ' + key)
        value = values[0]
        if key in _INTEGER_FIELDS:
            if not value.isascii() or not value.isdecimal():
                raise ValueError('Noninteger metadata field: ' + key)
            value = int(value)
        elif key == '.uses_dynamic_stack':
            if value not in ('true', 'false'):
                raise ValueError('Invalid dynamic-stack metadata')
            value = value == 'true'
        fields[key] = value
    offsets = list(map(int, re.findall(r'^\s+[- ]*\.offset:[ \t]*(\d+)[ \t]*$', block, re.M)))
    sizes = list(map(int, re.findall(r'^\s+[- ]*\.size:[ \t]*(\d+)[ \t]*$', block, re.M)))
    kinds = re.findall(r'^\s+[- ]*\.value_kind:[ \t]*(\S+)[ \t]*$', block, re.M)
    expected = {'.kernarg_segment_size': 96, '.kernarg_segment_align': 8,
                '.wavefront_size': 32, '.max_flat_workgroup_size': threads,
                '.uniform_work_group_size': 1, '.workgroup_processor_mode': 1,
                '.private_segment_fixed_size': 0,
                '.sgpr_spill_count': 0, '.vgpr_spill_count': 0,
                '.uses_dynamic_stack': False, '.symbol': symbol + '.kd'}
    if (offsets != list(range(0, 96, 8)) or
            sizes != [8] * 12 or
            kinds != ['global_buffer'] * 9 + ['by_value'] * 2 + ['global_buffer'] or
            any(fields[k] != value for k, value in expected.items()) or
            not 0 < fields['.sgpr_count'] <= 128 or not 0 < fields['.vgpr_count'] <= 256):
        raise ValueError('Q2 feature64 ABI, execution mode or resource contract differs')
    normalized = re.sub(r'(?m)^(    \.(?:name|symbol):)[ \t]*\S+[ \t]*$',
                        r'\1 <kernel>', block)
    return dict(fields=fields, kernel_count=len(names), normalized=normalized)


def inspect(image, obj, role, *, readelf, objdump):
    image, obj = Path(image), Path(obj)
    if any(p.is_symlink() or not p.is_file() or not 0 < p.stat().st_size <= 128 * 1024**2
           for p in (image, obj)):
        raise ValueError('Invalid numerical image/object')
    raw = obj.read_bytes()
    spans = codeobject_spans(raw)
    if len(spans) != 1 or raw[spans[0][0]:sum(spans[0])] != image.read_bytes():
        raise ValueError('Object/image binding differs')
    notes = subprocess.check_output([readelf, '--notes', str(image)], text=True, timeout=30)
    names = re.findall(r'^    \.name:[ \t]*(\S+)[ \t]*$', notes, re.M)
    threads = 128 if role == 'candidate' else 256
    if role == 'native':
        symbol = NATIVE_SYMBOL
        if hashlib.sha256(raw).hexdigest() != NATIVE_OBJECT or hashlib.sha256(image.read_bytes()).hexdigest() != NATIVE_IMAGE:
            raise ValueError('Wrong selected original routed object/image')
    else:
        key = ('RoutedQ2Feature64KernelI' if role == 'candidate' else 'RoutedQ2HalfStorageKernelI')
        selected = [n for n in names if key in n and 'WeightTypeE10ELi' + str(threads // 2) + 'ELi48ELi2E' in n]
        if len(names) != 1 or len(selected) != 1:
            raise ValueError('Expected one exact private Q2 template instance')
        symbol = selected[0]
    meta = metadata(notes, symbol, threads)
    _, descriptor = kernel_descriptor(image, symbol)
    fields = meta['fields']
    if (struct.unpack_from('<III', descriptor, 0) !=
            (fields['.group_segment_fixed_size'], fields['.private_segment_fixed_size'], 96) or
            (struct.unpack_from('<I', descriptor, 48)[0] >> 29) & 1 != 1):
        raise ValueError('Descriptor disagrees with Q2 metadata')
    text = subprocess.check_output([objdump, '--mcpu=gfx1151', '--disassemble-symbols=' + symbol,
                                    '-d', str(image)], text=True, timeout=30)
    isa = count_function(image, symbol, text)
    _, _, function = function_extent(image, symbol)
    return dict(path=str(image), object_path=str(obj), symbol=symbol,
                object_sha256=hashlib.sha256(raw).hexdigest(),
                image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                metadata=meta, ISA=isa, _descriptor=descriptor, _function=function)


def candidate_descriptor_controls(native, candidate):
    """Only LDS bytes, validated relocation and VGPR allocation may differ.

    LLVM Support/AMDHSAKernelDescriptor.h: GRANULATED_WORKITEM_VGPR_COUNT is
    RSRC1 bits0..5. In particular, preserve every rounding/denormal, IEEE,
    clamp, execution-mode, SGPR, scratch and argument-control bit.
    Descriptor/image binding and all three segment sizes are checked by inspect.
    """
    if len(native) != 64 or len(candidate) != 64:
        raise ValueError('Invalid Q2 descriptor size')
    def normalize(raw):
        result = bytearray(raw)
        result[0:4] = b'\0' * 4
        result[16:24] = b'\0' * 8
        rsrc1 = struct.unpack_from('<I', result, 48)[0]
        struct.pack_into('<I', result, 48, rsrc1 & ~63)
        return bytes(result)
    if normalize(native) != normalize(candidate):
        raise ValueError('Q2 candidate changes descriptor numerical/execution controls')


def compare(native, sentinel, candidate):
    def relocated(raw):
        value = bytearray(raw)
        value[16:24] = b'\0' * 8
        return bytes(value)
    if (native['_function'] != sentinel['_function'] or
            relocated(native['_descriptor']) != relocated(sentinel['_descriptor']) or
            native['metadata']['normalized'] != sentinel['metadata']['normalized']):
        raise ValueError('Q2 extraction sentinel changes native code/descriptor/metadata')
    # Candidate feature ownership intentionally changes instructions/resources.
    # ABI and floating execution mode are verified separately, never normalized.
    if native['metadata']['fields']['.group_segment_fixed_size'] != 18560:
        raise ValueError('Native Q2 LDS differs from the selected code object')
    if native['ISA']['code_sha256'] != 'c77bedff56dbba449c68ef1667499ea993fbc6d1e8081cc53ec77048f9e9562c':
        raise ValueError('Native instruction identity differs from the selected control')
    candidate_descriptor_controls(native['_descriptor'], candidate['_descriptor'])
    return dict(passed=True, extraction_instruction_bytes_exact=True,
                extraction_descriptor_equal_except_validated_entry_offset=True,
                full_selected_metadata_equal_except_name=True,
                candidate_descriptor_controls_equal_except_LDS_relocation_VGPR=True,
                candidate_geometry_threads=128, native_geometry_threads=256,
                selected_control_recompiled=False, sentinel_linked=False,
                GPU_used=False, numerical_parity_verified=False,
                loaded_image_verified=False, performance_measured=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for role in ('native', 'sentinel', 'candidate'):
        for kind in ('image', 'object'):
            p.add_argument('--' + role + '-' + kind, type=Path, required=True)
    p.add_argument('--readelf', default='/opt/rocm/llvm/bin/llvm-readelf')
    p.add_argument('--objdump', default='/opt/rocm/llvm/bin/llvm-objdump')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    roles = {role: inspect(getattr(a, role + '_image'), getattr(a, role + '_object'), role,
                           readelf=a.readelf, objdump=a.objdump)
             for role in ('native', 'sentinel', 'candidate')}
    result = compare(**roles)
    result['roles'] = {role: {k: v for k, v in row.items() if not k.startswith('_')}
                       for role, row in roles.items()}
    with a.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'roles'}))


if __name__ == '__main__':
    main()
