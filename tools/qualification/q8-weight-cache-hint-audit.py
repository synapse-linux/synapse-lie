# SPDX-License-Identifier: MIT
"""Full-function static audit of the selected CU control and private Q8 hints.

No device launch. Cache flags, resource metadata and instruction counts are not
numerical, residency, dynamic traffic, occupancy or performance measurements.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

from amdgpu_function_isa import count_function, function_extent, kernel_descriptor
from amdgpu_metadata import read_kernel_notes
from hip_codeobjects import extract_codeobjects

NATIVE = ('_ZN3lie8qwen_hip6vectorL24mul_mat_vec_q8_k_cu_modeEPKNS_11hip_formats'
          '10block_q8_0EPKNS2_10block_q8_1EPf')
CANDIDATE = NATIVE.replace('L24mul_mat_vec_q8_k_cu_mode', 'L28mul_mat_vec_q8_k_weight_hint')
REFERENCE_SHA256 = 'd7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c'
REFERENCE_FUNCTION_SHA256 = 'ceebbfbd80a04fcbc8d9d3ee1c90d21a179e91d2c38c0ef10380600bbed27f8f'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized_note(row):
    block = row['complete_selected_block']
    for key in ('.name', '.symbol', '.vgpr_count', '.sgpr_count'):
        block, n = re.subn(r'(?m)^(    ' + re.escape(key) + r':)[ \t]*\S+[ \t]*$',
                           r'\1 <variant>', block)
        if n != 1:
            raise ValueError('Missing/ambiguous full Q8 metadata field: ' + key)
    return block


def validate_notes(row, symbol):
    f = row['fields']
    fixed = {'.name': symbol, '.symbol': symbol + '.kd',
             '.group_segment_fixed_size': 2560, '.private_segment_fixed_size': 0,
             '.kernarg_segment_size': 24, '.kernarg_segment_align': 8,
             '.wavefront_size': 32, '.max_flat_workgroup_size': 64,
             '.uniform_work_group_size': 1, '.workgroup_processor_mode': 0,
             '.uses_dynamic_stack': False, '.sgpr_spill_count': 0, '.vgpr_spill_count': 0}
    if (row['target'] != 'amdgcn-amd-amdhsa--gfx1151' or
            type(row['kernel_count']) is not int or row['kernel_count'] != 1):
        raise ValueError('Expected exactly one gfx1151 Q8 kernel per image')
    for key, expected in fixed.items():
        if type(f[key]) is not type(expected) or f[key] != expected:
            raise ValueError('Q8 ABI/resource invariant differs: ' + key)
    for key, maximum in (('.vgpr_count', 256), ('.sgpr_count', 128)):
        if type(f[key]) is not int or not 0 < f[key] <= maximum:
            raise ValueError('Invalid Q8 resource count: ' + key)
    block = row['complete_selected_block']
    for key, expected in (
            ('.offset', ['0', '8', '16']), ('.size', ['8'] * 3),
            ('.value_kind', ['global_buffer'] * 3), ('.address_space', ['global'] * 3),
            ('.actual_access', ['read_only', 'read_only', 'write_only'])):
        values = re.findall(r'^\s+(?:- )?' + re.escape(key) + r':[ \t]*(\S+)[ \t]*$', block, re.M)
        if values != expected:
            raise ValueError('Original three-pointer Q8 argument contract differs: ' + key)


def descriptor_controls(raw):
    if len(raw) != 64:
        raise ValueError('Invalid Q8 descriptor size')
    body = bytearray(raw)
    body[16:24] = bytes(8)  # Entry relocation is validated by kernel_descriptor.
    # GFX11 wave32: only VGPR allocation and instruction prefetch may vary.
    rsrc3 = struct.unpack_from('<I', body, 44)[0]
    struct.pack_into('<I', body, 44, rsrc3 & ~0x3f0)
    rsrc1 = struct.unpack_from('<I', body, 48)[0]
    struct.pack_into('<I', body, 48, rsrc1 & ~0x3f)
    return bytes(body)


def validate_descriptor(raw, notes):
    if len(raw) != 64 or struct.unpack_from('<III', raw) != (2560, 0, 24):
        raise ValueError('Q8 descriptor segments/arguments differ')
    rsrc3 = struct.unpack_from('<I', raw, 44)[0]
    rsrc1 = struct.unpack_from('<I', raw, 48)[0]
    if rsrc3 & 15 or rsrc1 & 0x3c0 or rsrc1 & (1 << 29):
        raise ValueError('Q8 descriptor reserved fields or CU mode differ')
    reserved = ((rsrc1 & 63) + 1) * 8
    if not notes['fields']['.vgpr_count'] <= reserved <= 256:
        raise ValueError('Q8 descriptor VGPR reservation is inconsistent')
    return dict(descriptor_reserved_VGPR=reserved,
                instruction_prefetch_bytes=((rsrc3 >> 4) & 63) * 128)


def inspect_function(image, symbol, disassembly):
    row = count_function(image, symbol, disassembly)
    ops = row['instructions']
    # ROCm LLVM22 prints the exact signed-dot packets as iu8 plus neg_lo;
    # LLVM23 prints the i8 alias. count_function already binds every packet
    # byte to the ELF. Accept only the signed operand form of the older text.
    signed_dots = ops.get('v_dot4_i32_i8', 0)
    old_dots = [line for line in disassembly.splitlines()
                if re.match(r'^\s*v_dot4_i32_iu8\b', line)]
    if any(not re.search(r'\bneg_lo:\[1,\s*1,\s*0\]', line) for line in old_dots):
        raise ValueError('Q8 dot operands must retain the signed-byte contract')
    signed_dots += len(old_dots)
    if (ops.get('s_barrier') != 1 or ops.get('global_store_b32') != 1 or
            not signed_dots or not ops.get('v_cvt_f32_f16_e32') or
            not ops.get('v_cvt_f32_i32_e32') or not ops.get('v_fmac_f32_e32') or
            not ops.get('ds_load_b32') or not ops.get('ds_store_b32')):
        raise ValueError('Missing original Q8 dot/float/reduction/publication operations')
    if any('atomic' in op or 'scratch_' in op for op in ops):
        raise ValueError('Unexpected Q8 atomic/scratch instruction')
    # Report every static flagged global load. Address-domain attribution still
    # requires source/IR and numerical gates; flags alone do not identify weights.
    lines = [line.strip() for line in disassembly.splitlines()
             if re.match(r'^\s*global_load_', line) and re.search(r'\b(?:slc|dlc)\b', line)]
    row['cache_flagged_global_load_lines'] = lines
    row['cache_flags_prove_weight_address_domain'] = False
    return row


def compare_records(reference, control, candidate):
    for row, symbol in ((reference, NATIVE), (control, NATIVE), (candidate, CANDIDATE)):
        validate_notes(row['notes'], symbol)
        validate_descriptor(row['descriptor'], row['notes'])
    if (reference['function'] != control['function'] or
            reference['notes'] != control['notes'] or
            reference['descriptor'][:16] + reference['descriptor'][24:] !=
            control['descriptor'][:16] + control['descriptor'][24:]):
        raise ValueError('Recompiled selected CU control is not extraction-neutral')
    if normalized_note(control['notes']) != normalized_note(candidate['notes']):
        raise ValueError('Complete Q8 metadata differs beyond name/register counts')
    if descriptor_controls(control['descriptor']) != descriptor_controls(candidate['descriptor']):
        raise ValueError('Q8 numerical/nonallocation descriptor controls changed')
    if control['function'] == candidate['function']:
        raise ValueError('Hinted complete Q8 machine function is unchanged')
    if not candidate['ISA']['cache_flagged_global_load_lines']:
        raise ValueError('No actual global-load cache-policy flags in hinted Q8 function')


def audit(reference, control_object, candidate_object, output, readelf, objdump):
    reference, output = Path(reference), Path(output)
    for path, bound in ((reference, 64 * 1024**2), (Path(control_object), 128 * 1024**2),
                        (Path(candidate_object), 128 * 1024**2)):
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= bound:
            raise ValueError('Missing/invalid/oversized Q8 audit input')
    if sha(reference) != REFERENCE_SHA256:
        raise ValueError('Retained selected CU reference image differs')
    if hashlib.sha256(function_extent(reference, NATIVE)[2]).hexdigest() != REFERENCE_FUNCTION_SHA256:
        raise ValueError('Retained selected CU complete function differs')
    output.mkdir(parents=True, exist_ok=False)
    commands = []

    def execute(label, argv):
        p = subprocess.run(list(map(str, argv)), capture_output=True, timeout=90)
        (output / (label + '.stdout')).write_bytes(p.stdout)
        (output / (label + '.stderr')).write_bytes(p.stderr)
        commands.append(dict(argv=list(map(str, argv)), actual_exit_code=p.returncode))
        (output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        if p.returncode:
            raise ValueError('Static Q8 inspection command failed: ' + label)
        return p.stdout.decode()

    images = {'reference': reference}
    for role, obj in (('control', control_object), ('candidate', candidate_object)):
        paths = extract_codeobjects(obj, output / (role + '-images'))
        if len(paths) != 1:
            raise ValueError('Expected one full Q8 code object per imported numerical object')
        images[role] = paths[0]
    rows = {}
    for role, symbol in (('reference', NATIVE), ('control', NATIVE), ('candidate', CANDIDATE)):
        image = images[role]
        notes = read_kernel_notes(execute(role + '-notes', [readelf, '--notes', image]), symbol)
        validate_notes(notes, symbol)
        descriptor = kernel_descriptor(image, symbol)[1]
        allocation = validate_descriptor(descriptor, notes)
        text = execute(role + '-ISA', [objdump, '--mcpu=gfx1151',
                                      '--disassemble-symbols=' + symbol, '-d', image])
        rows[role] = dict(notes=notes, descriptor=descriptor,
                         function=function_extent(image, symbol)[2],
                         ISA=inspect_function(image, symbol, text), allocation=allocation,
                         image_sha256=sha(image))
    compare_records(rows['reference'], rows['control'], rows['candidate'])
    result = dict(passed=True, CPU_only=True, GPU_used=False, commands=commands,
        reference_image_sha256=sha(reference), reference_function_sha256=REFERENCE_FUNCTION_SHA256,
        control_extraction_machine_function_metadata_descriptor_exact=True,
        roles={role:{k:(v.hex() if k == 'descriptor' else v) for k,v in row.items()
                     if k != 'function'} for role,row in rows.items()},
        objects={role:dict(path=str(path),sha256=sha(path))for role,path in
                 (('control', control_object), ('candidate', candidate_object))},
        tools={str(p):sha(p) for p in (Path(readelf), Path(objdump))},
        source_sha256=sha(__file__), numerical_GPU_qualified=False,
        weight_only_cache_domain_verified=False, loaded_image_verified=False,
        performance_measured=False, physical_bandwidth_or_occupancy_measured=False,
        normal_default_changed=False, future_grant=False)
    (output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'control-object', 'candidate-object', 'output', 'readelf', 'objdump'):
        p.add_argument('--' + name, required=True, type=Path)
    a = p.parse_args()
    report = audit(a.reference, a.control_object, a.candidate_object, a.output, a.readelf, a.objdump)
    print(json.dumps(dict(passed=report['passed'], CPU_only=True, GPU_used=False)))
