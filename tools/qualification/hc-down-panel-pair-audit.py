# SPDX-License-Identifier: MIT
"""Complete native/paired HC machine functions, ABI and numerical mode controls.

Static inspection only: no model/GPU launch, occupancy or throughput evidence.
Uses the project's bounded ELF/note readers; no optional YAML/ELF dependency.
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

NATIVE = '_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_124HcDownFixedSurfaceKernelEPKtS4_PfP6__half'
CANDIDATE = NATIVE.replace('24HcDownFixedSurfaceKernel', '21HcDownPanelPairKernel')
RESOURCE_FIELDS = ('.vgpr_count', '.sgpr_count')
REQUIRED_OPS = ('global_load_b128', 'ds_load_b128', 'ds_store_b128',
                'v_exp_f32_e32', 'v_cvt_f16_f32_e32',
                'global_store_b32', 'global_store_b16', 's_barrier')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arguments(block):
    """Read exactly the four explicit original buffer arguments, without YAML."""
    chunks = re.split(r'(?m)^      - \.actual_access:[ \t]*', block)
    if len(chunks) != 5 or chunks[0]:
        raise ValueError('Expected exactly four explicit HC pointer arguments')
    rows = []
    for i, text in enumerate(chunks[1:]):
        lines = text.splitlines()
        row = {'.actual_access': lines[0].strip()}
        for line in lines[1:]:
            if not line.startswith('        '):
                break
            match = re.fullmatch(r'        (\.[a-z_]+):[ \t]+(\S+)', line)
            if not match or match[1] in row:
                raise ValueError('Ambiguous/unsupported HC argument property')
            row[match[1]] = match[2]
        expected = {'.actual_access': 'read_only' if i < 2 else 'write_only',
                    '.address_space': 'global', '.offset': str(i*8),
                    '.size': '8', '.value_kind': 'global_buffer'}
        if row != expected:
            raise ValueError('HC explicit pointer argument differs')
        rows.append(row)
    return rows


def normalized_block(notes):
    block = notes['complete_selected_block']
    symbol = notes['fields']['.name']
    block = re.sub(r'(?m)^    \.name:[ \t]*'+re.escape(symbol)+r'[ \t]*$',
                   '    .name: <operator>', block)
    block = re.sub(r'(?m)^    \.symbol:[ \t]*'+re.escape(symbol)+r'\.kd[ \t]*$',
                   '    .symbol: <operator>.kd', block)
    for key in RESOURCE_FIELDS:
        block = re.sub(r'(?m)^    '+re.escape(key)+r':[ \t]*[0-9]+[ \t]*$',
                       '    '+key+': <resource>', block)
    return block


def validate_pair(native, candidate):
    for notes, expected in ((native, NATIVE), (candidate, CANDIDATE)):
        row = notes['fields']
        if notes['target'] != 'amdgcn-amd-amdhsa--gfx1151' or row['.name'] != expected:
            raise ValueError('Wrong HC target/symbol')
        arguments(notes['complete_selected_block'])
        fixed = {'.kernarg_segment_size': 32, '.kernarg_segment_align': 8,
                 '.max_flat_workgroup_size': 256, '.uniform_work_group_size': 1,
                 '.wavefront_size': 32, '.workgroup_processor_mode': 1,
                 '.group_segment_fixed_size': 50688, '.private_segment_fixed_size': 0,
                 '.vgpr_spill_count': 0, '.sgpr_spill_count': 0,
                 '.uses_dynamic_stack': False, '.symbol': expected+'.kd'}
        for key, value in fixed.items():
            if type(row[key]) is not type(value) or row[key] != value:
                raise ValueError('HC ABI/resource invariant differs: '+key)
        for key, bound in (('.vgpr_count', 256), ('.sgpr_count', 128)):
            if type(row[key]) is not int or not 0 < row[key] <= bound:
                raise ValueError('Invalid HC resource count: '+key)
    if normalized_block(native) != normalized_block(candidate):
        raise ValueError('Complete HC metadata differs beyond names/register counts')
    return dict(explicit_arguments=4, kernarg_bytes=32, wavefront_size=32,
                threads=256, source_and_metadata_LDS_bytes=50688,
                complete_ABI_and_nonresource_properties_equal=True,
                scratch_and_spills_zero=True, occupancy_measured=False)


def descriptor_controls(descriptor):
    if len(descriptor) != 64:
        raise ValueError('HC descriptor length differs')
    # gfx1151 follows the GFX11 wave32 descriptor ABI documented in
    # https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor
    # Entry relocation, VGPR allocation and code instruction-prefetch length may
    # differ. SGPR-allocation bits are reserved on GFX11, not an allowed delta.
    # Numerical modes, resource-enable and all remaining bytes stay exact.
    out = bytearray(descriptor)
    out[16:24] = bytes(8)
    rsrc3 = struct.unpack_from('<I', out, 44)[0]
    struct.pack_into('<I', out, 44, rsrc3 & ~0x3f0)
    value = struct.unpack_from('<I', out, 48)[0]
    struct.pack_into('<I', out, 48, value & ~0x3f)
    return bytes(out)


def validate_descriptors(native, candidate, native_notes, candidate_notes):
    if descriptor_controls(native) != descriptor_controls(candidate):
        raise ValueError('HC numerical/nonallocation descriptor controls changed')
    reserved = []
    for body, notes in ((native, native_notes), (candidate, candidate_notes)):
        group, private, kernarg = struct.unpack_from('<III', body)
        if (group, private, kernarg) != (50688, 0, 32):
            raise ValueError('HC descriptor resource/ABI sizes differ')
        rsrc3 = struct.unpack_from('<I', body, 44)[0]
        rsrc1 = struct.unpack_from('<I', body, 48)[0]
        if rsrc3 & 15 or rsrc1 & 0x3c0:
            raise ValueError('Reserved GFX11 wave32 descriptor fields are nonzero')
        vgpr = ((rsrc1 & 63)+1)*8
        if not notes['fields']['.vgpr_count'] <= vgpr <= 256:
            raise ValueError('HC descriptor VGPR reservation is inconsistent')
        reserved.append(vgpr)
    return reserved


def inspect_function(image, name, text):
    inventory = count_function(image, name, text)
    ops = inventory['instructions']
    wmma = {key:value for key,value in ops.items() if key.startswith('v_wmma')}
    if not wmma or set(wmma) != {'v_wmma_f32_16x16x16_f16'}:
        raise ValueError('Missing or different original F16/F32 WMMA arithmetic')
    for opcode in REQUIRED_OPS:
        if ops.get(opcode, 0) <= 0:
            raise ValueError('Missing original HC operation: '+opcode)
    return inventory


def audit(obj, reference, reference_sha256, function_sha256, output, readelf, objdump):
    obj, reference, output = map(Path, (obj, reference, output))
    if sha(reference) != reference_sha256:
        raise ValueError('Retained actual-model HC image SHA256 differs')
    if hashlib.sha256(function_extent(reference, NATIVE)[2]).hexdigest() != function_sha256:
        raise ValueError('Retained actual-model HC function SHA256 differs')
    output.mkdir(parents=True, exist_ok=False)
    images = extract_codeobjects(obj, output/'images')
    if len(images) != 1:
        raise ValueError('Expected one complete two-kernel HC image')
    image = images[0]

    def execute(label, argv):
        child = subprocess.run(list(map(str, argv)), capture_output=True, text=True, timeout=90)
        (output/(label+'.txt')).write_text(child.stdout)
        (output/(label+'.stderr')).write_text(child.stderr)
        if child.returncode:
            raise ValueError('Static HC command failed: '+label)
        return child.stdout

    old_text = execute('native-notes', [readelf, '--notes', reference])
    new_text = execute('candidate-notes', [readelf, '--notes', image])
    names = re.findall(r'^    \.name:[ \t]*(\S+)[ \t]*$', new_text, re.M)
    if set(names) != {NATIVE, CANDIDATE} or len(names) != 2:
        raise ValueError('Unexpected private HC kernel inventory')
    old = read_kernel_notes(old_text, NATIVE)
    parent = read_kernel_notes(new_text, NATIVE)
    candidate = read_kernel_notes(new_text, CANDIDATE)
    if old != {**parent, 'kernel_count': old['kernel_count']}:
        raise ValueError('Retained native complete metadata changed')
    if function_extent(reference, NATIVE)[2] != function_extent(image, NATIVE)[2]:
        raise ValueError('Retained native complete machine function changed')
    before = kernel_descriptor(reference, NATIVE)[1]
    after = kernel_descriptor(image, NATIVE)[1]
    if before[:16]+before[24:] != after[:16]+after[24:]:
        raise ValueError('Retained native descriptor changed beyond entry relocation')
    pair = validate_pair(parent, candidate)
    descriptors = [after, kernel_descriptor(image, CANDIDATE)[1]]
    reserved = validate_descriptors(*descriptors, parent, candidate)
    roles = {}
    for index, (role, name, notes) in enumerate((('parent', NATIVE, parent),
                                               ('candidate', CANDIDATE, candidate))):
        text = execute(role+'-ISA', [objdump, '--mcpu=gfx1151',
                                    '--disassemble-symbols='+name, '-d', image])
        inventory = inspect_function(image, name, text)
        roles[role] = dict(metadata=notes, ISA=inventory,
            descriptor_hex=descriptors[index].hex(), descriptor_reserved_VGPR=reserved[index],
            descriptor_instruction_prefetch_bytes=((struct.unpack_from('<I', descriptors[index], 44)[0] >> 4) & 63)*128,
            disassembly_sha256=sha(output/(role+'-ISA.txt')))
    if roles['parent']['ISA']['code_sha256'] == roles['candidate']['ISA']['code_sha256']:
        raise ValueError('Private HC machine function is unchanged')
    result = dict(passed=True, CPU_only=True, GPU_used=False,
        object=dict(sha256=sha(obj), bytes=obj.stat().st_size),
        image=dict(sha256=sha(image), bytes=image.stat().st_size),
        reference_image_sha256=sha(reference), reference_function_sha256=function_sha256,
        native_function_metadata_descriptor_exact=True, pair=pair,
        function_symbols=dict(parent=NATIVE, candidate=CANDIDATE), resources=roles,
        numerical_GPU_qualified=False, performance_measured=False,
        physical_bandwidth_or_occupancy_measured=False, normal_default_changed=False,
        future_grant=False)
    (output/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['object', 'reference', 'output', 'readelf', 'objdump']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--reference-sha256', required=True)
    parser.add_argument('--function-sha256', required=True)
    args = parser.parse_args()
    result = audit(args.object, args.reference, args.reference_sha256,
                   args.function_sha256, args.output, args.readelf, args.objdump)
    print(json.dumps(dict(passed=result['passed'], GPU_used=False,
                         function_symbols=result['function_symbols'])))
