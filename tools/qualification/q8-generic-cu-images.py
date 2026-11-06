# SPDX-License-Identifier: MIT
"""Static native/WGP-sentinel/CU audit; never loads or executes device code.

The imported native image stays exact. A separately compiled WGP sentinel must
prove that source extraction/renaming preserves machine code and its descriptor
before a CU-mode measurement can be attributed. The sentinel is not a runtime
arm and must not be linked into the operator client. Actual numerical outputs,
loaded-image custody and timings remain separate gates.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

from amdgpu_function_isa import count_function, function_extent, kernel_descriptor
from hip_codeobjects import codeobject_spans


NATIVE_SYMBOL = ('_ZN3lie8qwen_hip6vectorL14mul_mat_vec_q8ILi1ELb0ELi1ELb0ELb0ELb1ELi1ELb0'
                 'EEEvPKvS4_PKNS_11hip_formats10block_q8_1EPfjjjj')
PRIVATE_SYMBOL = NATIVE_SYMBOL.replace('L14mul_mat_vec_q8', 'L25mul_mat_vec_q8_generic_cu')
NATIVE_IMAGE_SHA256 = 'c01bc61e12889382d01573c2415f58657a8167df43316b580074cce74658844e'
NATIVE_OBJECT_SHA256 = 'a008486bb96e6d2bd78c23a0544632bab937ee44abc78d83fb80687e5ca399fa'
_INTEGER_FIELDS = (
    '.group_segment_fixed_size', '.kernarg_segment_align', '.kernarg_segment_size',
    '.max_flat_workgroup_size', '.private_segment_fixed_size', '.sgpr_count',
    '.sgpr_spill_count', '.uniform_work_group_size', '.vgpr_count', '.vgpr_spill_count',
    '.wavefront_size', '.workgroup_processor_mode')


def metadata(text, symbol, mode):
    """Narrow, fail-closed reader of the retained LLVM notes representation.

    General YAML acceptance is unnecessary here. Preserve all selected kernel
    lines, including access qualifiers and language data, for full comparison.
    """
    if (type(mode) is not int or mode not in (0, 1) or text.count('amdhsa.kernels:') != 1 or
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
    expected = {'.kernarg_segment_size': 48, '.kernarg_segment_align': 8,
                '.wavefront_size': 32, '.max_flat_workgroup_size': 32,
                '.uniform_work_group_size': 1, '.workgroup_processor_mode': mode,
                '.group_segment_fixed_size': 0, '.private_segment_fixed_size': 0,
                '.sgpr_spill_count': 0, '.vgpr_spill_count': 0,
                '.uses_dynamic_stack': False, '.symbol': symbol + '.kd'}
    if (offsets != [0, 8, 16, 24, 32, 36, 40, 44] or
            sizes != [8, 8, 8, 8, 4, 4, 4, 4] or
            kinds != ['global_buffer'] * 4 + ['by_value'] * 4 or
            any(fields[k] != value for k, value in expected.items()) or
            not 0 < fields['.sgpr_count'] <= 128 or not 0 < fields['.vgpr_count'] <= 256):
        raise ValueError('Generic Q8 ABI, execution mode or resource contract differs')
    normalized = re.sub(r'(?m)^(    \.(?:name|symbol):)[ \t]*\S+[ \t]*$',
                        r'\1 <kernel>', block)
    normalized = re.sub(r'(?m)^(    \.workgroup_processor_mode:)[ \t]*[01][ \t]*$',
                        r'\1 <mode>', normalized)
    return dict(fields=fields, kernel_count=len(names), normalized=normalized)


def normalized_descriptor(raw):
    """Ignore only the already-validated entry offset and WGP mode bit29.

    LLVM AMDGPUUsage: descriptor64 bytes, entry at16, COMPUTE_PGM_RSRC1 at48.
    Every other byte (including all floating-point controls) remains compared.
    """
    if len(raw) != 64:
        raise ValueError('Invalid kernel descriptor size')
    result = bytearray(raw)
    result[16:24] = b'\0' * 8
    value = struct.unpack_from('<I', result, 48)[0]
    struct.pack_into('<I', result, 48, value & ~(1 << 29))
    return bytes(result)


def inspect_image(path, symbol, mode):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 64 * 1024**2:
        raise ValueError('Invalid or oversized AMDGPU image')
    notes = subprocess.check_output(['llvm-readelf', '--notes', str(path)], text=True, timeout=30)
    meta = metadata(notes, symbol, mode)
    address, _, body = function_extent(path, symbol)
    descriptor_address, descriptor = kernel_descriptor(path, symbol)
    if (struct.unpack_from('<I', descriptor, 48)[0] >> 29) & 1 != mode:
        raise ValueError('Descriptor and metadata disagree on WGP/CU mode')
    if struct.unpack_from('<III', descriptor, 0) != (0, 0, 48):
        raise ValueError('Descriptor and metadata disagree on segments/arguments')
    text = subprocess.check_output(['llvm-objdump', '--mcpu=gfx1151',
                                   '--disassemble-symbols=' + symbol, '-d', str(path)],
                                  text=True, timeout=30)
    isa = count_function(path, symbol, text)
    return dict(path=str(path), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                symbol=symbol, function_address=address, descriptor_address=descriptor_address,
                descriptor_sha256=hashlib.sha256(descriptor).hexdigest(),
                metadata=meta, ISA=isa, _function=body, _descriptor=descriptor)


def bind_object(path, image, expected_sha256=None):
    """Bind the exact object imported by the later link to its whole image."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 128 * 1024**2:
        raise ValueError('Invalid or oversized numerical object')
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('Imported native object differs from selected control')
    spans = codeobject_spans(raw)
    if len(spans) != 1 or raw[spans[0][0]:sum(spans[0])] != Path(image).read_bytes():
        raise ValueError('Object does not contain its single exact audited image')
    return dict(object_path=str(path), object_sha256=digest, object_bytes=len(raw))


def compare_records(native, sentinel, candidate):
    if native['_function'] != sentinel['_function']:
        raise ValueError('WGP extraction sentinel changes selected machine instructions')
    native_descriptor = native['_descriptor']
    for role, row, mode in [('native', native, 1), ('WGP sentinel', sentinel, 1),
                             ('CU candidate', candidate, 0)]:
        if ((struct.unpack_from('<I', row['_descriptor'], 48)[0] >> 29) & 1 != mode or
                row['metadata']['fields']['.workgroup_processor_mode'] != mode):
            raise ValueError('Invalid execution mode for ' + role)
        if normalized_descriptor(row['_descriptor']) != normalized_descriptor(native_descriptor):
            raise ValueError('Non-address/non-mode kernel descriptor difference: ' + role)
        if row['metadata']['normalized'] != native['metadata']['normalized']:
            raise ValueError('Non-name/non-mode kernel metadata difference: ' + role)
    # WGP must be exact even before clearing the CU/WGP bit; that bit is not a
    # permitted extraction difference. compare_records checks it explicitly.
    return dict(passed=True, extraction_instruction_bytes_exact=True,
                extraction_descriptor_equal_except_validated_entry_offset=True,
                CU_descriptor_equal_except_validated_entry_offset_and_WGP_bit=True,
                full_selected_metadata_equal_except_name_and_mode=True,
                new_selected_control_compilation_by_this_audit=False, sentinel_linked_by_this_audit=False,
                sentinel_executed_by_this_audit=False, client_link_not_inspected=True,
                GPU_used=False, numerical_parity_verified=False,
                loaded_image_verified=False, performance_measured=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-image', required=True, type=Path)
    parser.add_argument('--wgp-image', required=True, type=Path)
    parser.add_argument('--cu-image', required=True, type=Path)
    parser.add_argument('--native-object', required=True, type=Path)
    parser.add_argument('--wgp-object', required=True, type=Path)
    parser.add_argument('--cu-object', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    native = inspect_image(args.native_image, NATIVE_SYMBOL, 1)
    if native['image_sha256'] != NATIVE_IMAGE_SHA256 or native['metadata']['kernel_count'] != 96:
        raise ValueError('The exact selected native vector image is required')
    sentinel = inspect_image(args.wgp_image, PRIVATE_SYMBOL, 1)
    candidate = inspect_image(args.cu_image, PRIVATE_SYMBOL, 0)
    if any(row['metadata']['kernel_count'] != 1 for row in [sentinel, candidate]):
        raise ValueError('Expected one private kernel per new numerical image')
    native.update(bind_object(args.native_object, args.native_image, NATIVE_OBJECT_SHA256))
    sentinel.update(bind_object(args.wgp_object, args.wgp_image))
    candidate.update(bind_object(args.cu_object, args.cu_image))
    if len({row['object_sha256'] for row in [native, sentinel, candidate]}) != 3:
        raise ValueError('Native, sentinel and candidate require three distinct objects')
    result = compare_records(native, sentinel, candidate)
    result['roles'] = {role: {key: value for key, value in row.items() if not key.startswith('_')}
                       for role, row in [('native', native), ('WGP_sentinel', sentinel),
                                         ('CU_candidate', candidate)]}
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'roles'}))


if __name__ == '__main__':
    main()
